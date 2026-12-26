"""Offline policies: prefix replay only. Keep labels outside allocation."""
import sys,random,math,re
from collections import Counter
from itertools import accumulate
from statistics import mean
import numpy as np
from prepare import parse
from followup.design import *
from followup.allocate import fit,allocate,vote,METHODS
from report import root,summarize
MULTI='precalculus/62'
def parsed(text,dual):
    if not dual:return parse(text)
    # Accept one boxed literal pair in either order or two separate final boxes.
    m=re.findall(r'\\boxed\s*\{([^{}]+)\}',text.replace('\\{','').replace('\\}',''))
    if not m:return None
    value=m[-1].replace(r'\,','').replace(' ','').strip('[]()')
    pair=value.split(',') if ',' in value else m[-2:]
    if len(pair)==2 and all(re.fullmatch(r'[+-]?\d+',x.strip()) for x in pair):
        return ','.join(map(str,sorted(map(int,pair))))
    return None

def old(split):
    assert summarize(split)==load(root/(split+'_summary.json'))
    records={r['id']:r for f in root.glob('*/'+split+'_*.json') for r in load(f)['records']}
    return [(q['id'],q['level'],q['y'],[(s['pred'],s['length']) for s in records[q['id']]['samples']])
            for q in load('inputs/'+split+'.json')]

def hard(include_dual=False,exclude_cut=False):
    qs=load(ROOT/'hard.json')
    labels=load(ROOT/'answers.json')
    assert [r['id'] for r in qs]==[r['id'] for r in labels]
    data={}
    for d in DIES:
        xs=[]
        for i in range(BATCHES):
            x=load(ROOT/str(d)/f'h{i}.json')
            assert x['die']==d and x['seconds']>0 and len(x['records'])==8
            for j,r in enumerate(x['records']):
                assert r['seed']==3012000+d*10000+i*1000+j*80
                assert [s['index'] for s in r['samples']]==list(range(8))
                vs=[]
                for s in r['samples']:
                    assert len(s['tokens'])==s['length'] and 0<s['length']<=2048
                    assert s['finish'] in ('length','stop')
                    assert s['finish']!='length' or s['length']==2048
                    pred=parsed(s['text'],r['id']==MULTI)
                    vs.append((None if s['finish']=='length' and exclude_cut else pred,s['length']))
                data[r['id']]=vs
                xs.append(r['id'])
        assert xs==[q['id'] for q in qs[d-8::8]]
    assert len(data)==256 and MULTI in data
    return [(r['id'],r['level'],r['y'] if r['id']!=MULTI else '-3,5',data[r['id']])
            for r in labels if include_dual or r['id']!=MULTI]

def compare(x,y):
    diff=np.asarray(x,dtype=int)-np.asarray(y,dtype=int)
    w=int(sum(diff>0)); l=int(sum(diff<0))
    ci=np.percentile(np.random.default_rng(24813).choice(diff,(10000,len(diff))).mean(axis=1)*100,[2.5,97.5])
    p=min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(w=w,l=l,t=len(diff)-w-l,net_pp=float(diff.mean()*100),ci_pp=ci.tolist(),exact_p=p)

def oracle(tapes,golds,budget):
    costs=[]
    for t,y in zip(tapes,golds):
        for j in range(1,len(t)+1):
            if vote(t[:j])==y:
                costs.append(j-1)
                break
    return sum(c<=len(tapes)*(budget-1) for c in accumulate(sorted(costs)))

def replay(rows,model,budget,shuffle=0,details=False):
    ids,levels,golds,raw=zip(*rows)
    rng=random.Random(190170+shuffle)
    tapes=[rng.sample(t,len(t)) if shuffle else t for t in raw]
    ballots={}
    choices={}
    metrics={}
    for method in METHODS:
        counts=allocate(tapes,budget,method,model,71983+shuffle)
        preds=[vote(t[:n]) for t,n in zip(tapes,counts)]
        hits=[int(a==b) for a,b in zip(preds,golds)]
        ballots[method]=hits
        choices[method]=counts
        tokens=sum(sum(x[1] for x in t[:n]) for t,n in zip(tapes,counts))
        metrics[method]=dict(correct=sum(hits),generated=sum(counts),tokens=tokens,unanswered=preds.count(None),
            by_level={str(l):sum(h for h,s in zip(hits,levels) if s==l) for l in sorted(set(levels))})
    ceiling=oracle(tapes,golds,budget)
    assert all(m['correct']<=ceiling for m in metrics.values())
    if details:
        for name in METHODS:
            metrics[name]['vs_uniform']=compare(ballots[name],ballots['uniform'])
        best=max(('uniform','random','margin','repair','retry_stop','length_margin'),key=lambda t:sum(ballots[t]))
        pair={key:compare(ballots['calibrated'],ballots[key]) for key in METHODS if key!='calibrated'}
        return dict(questions=len(ids),levels=dict(Counter(levels)),budget=budget,oracle=ceiling,
                    metrics=metrics,calibrated_vs=pair,strongest_simple=best,ids=ids,counts=choices,hits=ballots)
    return {k:dict(correct=v['correct'],tokens=v['tokens']) for k,v in metrics.items()}|{'oracle':dict(correct=ceiling)}
def evaluate(rows,model,shuffles):
    out={}
    for budget in [2,4]:
        r=replay(rows,model,budget,details=True)
        if shuffles:
            runs=[replay(rows,model,budget,i) for i in range(1,shuffles+1)]
            r['permutations']=runs
            r['perm_mean']={m:mean(a[m]['correct'] for a in runs) for m in runs[0]}
        out[str(budget)]=r
    return out
def export(name,rows,model,repeats=32):
    result=evaluate(rows,model,repeats)
    dump(ROOT/(name+'.json'),result)
    for k,a in result.items():
        print(name,k,a['questions'],a['oracle'],a['strongest_simple'],
              {m:(v['correct'],v['tokens']) for m,v in a['metrics'].items()})
        print('vs uniform',a['calibrated_vs']['uniform'],'perm',a.get('perm_mean'))
if __name__=='__main__':
    assert parsed(r'\boxed{-3,5}',True)=='-3,5'
    assert parsed(r'\boxed{-3}',True) is None
    assert parsed(r'\boxed{5},\boxed{-3}',True)=='-3,5'
    assert compare([1,1,1],[0,0,0])['exact_p']==.25
    model=fit([(y,tape) for _,_,y,tape in old('calib')])
    if '--pilot' in sys.argv:
        export('pilot-replay',old('pilot'),model)
    else:
        export('hard-replay',hard(),model)
        export('dual-replay',hard(True),model,0)
        export('strict-replay',hard(False,True),model,0)
