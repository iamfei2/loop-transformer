"""Paired inference. Questions travel in fixed 24-question cohorts across seeds."""
from collections import defaultdict
import numpy as np

def area(events,limit=128):
    # Walk backwards, including unanswered time as zero.
    right=limit;total=0.
    for t,y,*_ in reversed(events):
        assert 0<=t<=right and y in (0,1)
        total+=(right-t)*int(y);right=t
    return total/limit

def decomposition(tt,tb,bt,bb):
    # v(generator, publication). T: treatment, B: baseline.
    policy=((tt-tb)+(bt-bb))/2
    stream=((tt-bt)+(tb-bb))/2
    assert abs(tt-bb-policy-stream)<1e-12
    return dict(live=tt-bb,policy=policy,stream=stream,on_treatment=tt-tb,on_baseline=bt-bb)

def intervals(x,weights):
    rng=np.random.default_rng(735428)
    x=np.asarray(x,dtype=float);weights=np.asarray(weights,dtype=float)
    assert x.ndim==2 and len(x)==len(weights)
    # Make BLAS accumulation exact across CPU architectures. Each weighted sum and
    # each resampled total is below 2**53, and 1e-10 pp is far below reporting precision.
    totals=np.rint((x*weights[:,None])*1e10)
    assert np.max(np.abs(totals))*len(x)<2**53
    # All contrasts use exactly the same resampled units, including non-uniform stratum sizes.
    z=[]
    for _ in range(40):
        a=rng.integers(len(x),size=(250,len(x)))
        idx=np.arange(len(a))[:,None]*len(x)+a
        c=np.bincount(idx.ravel(),minlength=len(a)*len(x)).reshape(len(a),-1).astype(float)
        z.append((c@totals)/(c@weights)[:,None]/1e10)
    return np.round(np.percentile(np.concatenate(z),[2.5,97.5,1.25,98.75,.625,99.375],axis=0),10)

def contrasts(rows):
    names=list(rows[0]['values'])
    byid=defaultdict(dict);cohorts={};byseed=defaultdict(list)
    for r in rows:
        k,w,b=r['id'],r['seed'],r['cohort']
        assert w not in byid[k] and cohorts.setdefault(k,b)==b
        assert set(r['values'])==set(names)
        v=[100*r['values'][j] for j in names]
        byid[k][w]=v;byseed[w].append(v)
    assert all(set(v)=={0,1,2} for v in byid.values())
    units=sorted(byid)
    v=np.array([np.mean([byid[k][w] for w in range(3)],axis=0) for k in units])
    group=defaultdict(list)
    for k,x in zip(units,v,strict=True):group[cohorts[k]].append(x)
    group_means=[np.mean(g,axis=0) for g in group.values()]
    l=intervals(v,np.ones(len(v)));b=intervals(group_means,[len(g) for g in group.values()])
    seeds=np.array([np.mean(byseed[w],axis=0) for w in range(3)])
    def cis(t,j):
        return dict(ci95=t[0:2,j].tolist(),ci975=t[2:4,j].tolist(),ci9875=t[4:6,j].tolist())
    return {k:dict(questions=len(v),cohorts=len(group),pp=round(float(v[:,j].mean()),12),by_question=cis(l,j),
                   by_batch=cis(b,j),seed_pp=np.round(seeds[:,j],12).tolist()) for j,k in enumerate(names)}
