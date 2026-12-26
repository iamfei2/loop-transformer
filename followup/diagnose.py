"""Secondary diagnostics; no fitting. Reuse locked primary allocations."""
from statistics import mean,median
from collections import Counter
import random,itertools,math,time
from followup.cost import read_new,cv
from followup.replay import *

def top(t):return vote(t)
def sides(rows,result):
    ids,levels,golds,tapes=zip(*rows)
    assert list(ids)==result['ids']
    k=result['budget']
    def classify(t,y):
        p=top(t[:k])
        if p==y:return 'correct'
        if p is None:return 'no_answer'
        return 'wrong'
    out={}
    for m,counts in result['counts'].items():
        flows=Counter(); lengths=Counter()
        for t,y,n in zip(tapes,golds,counts):
            a=classify(t,y)
            b=top(t[:n])
            flows[a+'->'+('correct' if b==y else 'no_answer' if b is None else 'wrong')]+=1
            lengths[a]+=sum(z for _,z in t[:n])
        out[m]=dict(transitions=dict(flows),tokens_by_uniform_group=dict(lengths))
    return out

def token_oracle(rows,cap):
    # Given the fixed tapes, each recoverable question is worth one point.
    # The cheapest way to get it right is its earliest correct prefix.
    costs=[]
    first=sum(t[0][1] for _,_,_,t in rows)
    for i,l,y,t in rows:
        for j in range(1,len(t)+1):
            if top(t[:j])==y:
                costs.append(sum(z for _,z in t[1:j]))
                break
    return sum(c<=cap-first for c in itertools.accumulate(sorted(costs)))

def summary(name,rows):
    x=load(ROOT/(name+'-replay.json'))
    z=load(ROOT/(name+'-tokens.json'))
    first=[t[0][0] for _,_,_,t in rows]
    out=dict(n=len(rows),first_pass=sum(t[0][0]==y for _,_,y,t in rows),
        any_correct=sum(any(p==y for p,l in t) for _,_,y,t in rows),
        first_missing=first.count(None),missing=sum(p is None for _,_,_,t in rows for p,l in t))
    for k in [2,4]:
        a=x[str(k)]
        b=z[str(k)]
        bound=token_oracle(rows,b['cap'])
        assert max(m['correct'] for m in b['metrics'].values())<=bound
        out[str(k)]=dict(flows=sides(rows,a),token_oracle=bound)
        for mode,r in [('samples',a),('tokens',b)]:
            pairs=r['permutations']
            gap=[p['calibrated']['correct']-p['uniform']['correct'] if mode=='samples' else p['calibrated']-p['uniform'] for p in pairs]
            out[str(k)][mode]=dict(permutation_delta=mean(gap),min_delta=min(gap),max_delta=max(gap),positive=sum(g>0 for g in gap))
    return out

def secondary():
    short=[r for r in read_new()[0] if r['length']==64]
    delete_one={}
    for j in range(4,8):
        scores=cv([r for r in short if r['d']//2!=j])['spill']
        delete_one[str(j)]={k:v['mae_ms'] for k,v in scores.items()}
    hs=[load(f) for f in sorted(ROOT.glob('*/h?.json'))]
    rs=[r for h in hs for r in h['records']]
    assert len(rs)==256
    times=[]
    for d in DIES:
        start=time.strptime((ROOT/f'die{d}.log').read_text().split(' loading {')[0].splitlines()[-1],'%Y-%m-%dT%H:%M:%S')
        import calendar
        times.append(load(ROOT/str(d)/'status.json')['t']-calendar.timegm(start))
    return dict(hard=summary('hard',hard()),pilot=summary('pilot',old('pilot')),trim_holdout=delete_one,
       resources=dict(die_seconds=times,wall_s=max(times),die_hours=sum(times)/3600,
          peak_allocated_gib=max(h['peak_bytes'] for h in hs)/2**30,hard_prompt_lt128=sum(r['prompt']<128 for r in rs),
          hard_tokens=sum(s['length'] for r in rs for s in r['samples']),
          hard_truncated=sum(s['finish']=='length' for r in rs for s in r['samples'])))
if __name__=='__main__':dump(ROOT/'secondary.json',secondary())
