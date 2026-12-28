"""Statistics on published answers, paired by question across all three seeds."""
from statistics import mean
from collections import Counter,defaultdict
import math
import numpy as np
from p2b3.core import GRID,LIMIT,MARKS
from p2.stats import estimate,metrics,score

def validate_trace(a,x):
    ds=x['decisions']
    assert len(ds)<=len(GRID)
    last=0
    for n,phase,prior,take in ds:
        assert last<=n<=x['natural'] and phase in ('inside','closed','unknown')
        assert take==(phase=='inside' or a not in ('guard7','fallback') or (a=='fallback' and not prior))
        last=n
    if len(ds)<len(GRID):assert any(i<0 for t,h,i in x['events'])
    accepted=[];found={};counts=Counter();old=None
    seen=set();natural=False;prev=0
    for t,y,i,good,take,code,ms,lp,h,margin in x['proposals']:
        assert prev<=t<=LIMIT and 0<=ms<=t*1000 and y in (0,1)
        prev=t
        assert code in found or code==len(found)
        assert found.setdefault(code,(y,good))==(y,good)
        assert not y or good
        if i>=0 and a=='select' and good and old is not None and old[0]!=code:
            assert math.isfinite(margin) and take==(margin>0)
        else:assert margin is None
        if i==-1:
            assert take
            natural=True
        else:
            assert not natural and 0<=i<len(ds) and i not in seen and ds[i][3] and t>=GRID[i]
            seen.add(i)
            if a=='raw':assert take
            elif not good:assert not take
            else:
                counts[code]+=1
                if old is None or old[0]==code or a in ('grid','guard7','fallback'):assert take
                elif a=='vote':assert take==(counts[code]>=counts[old[0]])
                elif a=='confidence':assert take==(lp>=old[1])
                if take:old=code,lp
        if a=='confidence' and i>=0:assert math.isfinite(lp) and lp<=.01 and 0<=h<=math.log(8)+1e-6
        else:assert lp is None and h is None
        if take:accepted.append([t,y,i])
    assert sum(y for y,_ in found.values())<=1
    assert accepted==x['events']

def summarize(rows,a):
    m=metrics(rows,a)
    xs=[r['arms'][a] for r in rows]
    ds=[d for x in xs for d in x['decisions']]
    m.update(shots=sum(d[3] for d in ds),skipped=sum(not d[3] for d in ds),
             branch_charge=m['tokens']-m['natural'])
    fields='n invalid accepted up down missed protected first_correct invalid_damage invalid_protected'.split()
    def empty():return dict.fromkeys(fields,0)
    sel=empty();phases={p:empty() for p in ('inside','closed','unknown')}
    for v in phases.values():v.update(opportunities=0,taken=0,without_prior=0)
    for _,phase,prior,take in ds:
        v=phases[phase]
        v['opportunities']+=1;v['taken']+=int(take);v['without_prior']+=int(not prior)
    ms=[];probs=[]
    for x in xs:
        old=0;empty_answer=True
        for t,y,i,good,take,code,dt,lp,h,margin in x['proposals']:
            if i<0:continue
            ms.append(dt)
            if lp is not None and good:probs.append((lp,h,y))
            for v in [sel,phases[x['decisions'][i][1]]]:
                v['n']+=1;v['invalid']+=int(not good);v['accepted']+=int(take)
                if y>old:v['up' if take else 'missed']+=1
                if y<old:v['down' if take else 'protected']+=1
                if y and take and empty_answer:v['first_correct']+=1
                if old and not good:v['invalid_damage' if take else 'invalid_protected']+=1
            if take:old=y;empty_answer=False
    sel['mean_ms']=mean(ms) if ms else 0.
    sel['p95_ms']=float(np.percentile(ms,95)) if ms else 0.
    m.update(selection=sel,phases=phases)
    if probs:
        m['diagnostics']={}
        for j,k in enumerate(('mean_logp','top8_entropy')):
            cut=float(np.median([p[j] for p in probs]))
            m['diagnostics'][k]={'median':cut}
            for name,side in [('low',True),('high',False)]:
                ys=[y for *p,y in probs if (p[j]<=cut)==side]
                m['diagnostics'][k][name]=dict(n=len(ys),hits=sum(ys))
    return m

def confirm(rows):
    out={a:summarize(rows,a) for a in MARKS}
    def effect(a,b):
        return dict(estimate(rows,a,b),token_pct=100*(out[a]['tokens']/out[b]['tokens']-1),
                    shot_delta=out[a]['shots']-out[b]['shots'])
    comparisons=[('select','grid'),('grid','raw')]+[(a,'grid') for a in ('guard7','fallback','vote','confidence')]
    comparisons+=[('select',a) for a in ('guard7','fallback','vote','confidence')]
    contrasts={a+'-'+b:effect(a,b) for a,b in comparisons}
    replay={}
    for a in ('select','vote','confidence'):
        pairs=[]
        for r in rows:
            x=r['arms'][a]
            filtered=[p[:3] for p in x['proposals'] if p[2]<0 or p[3]]
            pairs.append(dict(id=r['id'],seed=r['seed'],arms={a:x,'all':dict(events=filtered)}))
        replay[a+'-all']=estimate(pairs,a,'all')
    return dict(metrics=out,contrasts=contrasts,primary='select-grid',passed=contrasts['select-grid']['ci975'][0]>0,
                replay=replay,sources={s:estimate([r for r in rows if r['source']==s],'select','grid')
                for s in sorted({r['source'] for r in rows})})

def interaction(panels):
    groups=defaultdict(list)
    for q,r in zip(panels['e2e'],panels['r1'],strict=True):
        assert (q['id'],q['seed'])==(r['id'],r['seed'])
        def effect(x):return score(x,'select')-score(x,'grid')
        groups[q['id']].append(100*(effect(q)-effect(r)))
    assert all(len(v)==3 for v in groups.values())
    x=np.array([mean(v) for v in groups.values()])
    rng=np.random.default_rng(735428)
    dist=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(100)])
    return dict(delta_pp=float(x.mean()),ci95=np.percentile(dist,[2.5,97.5]).tolist())
