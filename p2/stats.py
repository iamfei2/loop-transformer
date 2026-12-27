"""Cluster on the question, pairing both policies and retaining every seed."""
from p2.core import *
from p1.sensitivity import integrate
from p0f.analysis import compare,at
from statistics import mean
from collections import defaultdict,Counter
import numpy as np

def score(r,a):
    return integrate(r['arms'][a]['events'],0,LIMIT)
def choose(rows):
    def pair_score(a):
        keep={GRID.index(t) for t in PAIRS[a]}
        return mean(integrate([e for e in r['arms']['grid']['events'] if e[2]<0 or e[2] in keep],0,LIMIT) for r in rows)
    single={a:mean(score(r,a) for r in rows) for a in ONCE}
    pair={a:pair_score(a) for a in PAIRS}
    return dict(single=max(single,key=single.get),pair=max(pair,key=pair.get),
                single_live=single,pair_replay=pair)

def estimate(rows,a,b):
    byid=defaultdict(dict)
    def diff(r):return score(r,a)-score(r,b)
    for r in rows:
        u=byid[r['id']]
        assert r['seed'] not in u
        u[r['seed']]=diff(r)
    assert all(set(v)==set(range(3)) for v in byid.values())
    x=np.array([mean(v.values()) for v in byid.values()])
    rng=np.random.default_rng(735428)
    boot=np.concatenate([100*x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(100)])
    seeds=[]
    for w in range(3):
        q=[r for r in rows if r['seed']==w]
        def hits(k):return [at(r['arms'][k]['events'],LIMIT)==1 for r in q]
        seeds.append(dict(delta_pp=100*mean(diff(r) for r in q),final=compare(hits(a),hits(b))))
    return dict(ids=len(x),delta_pp=100*float(x.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
         ci975=np.percentile(boot,[1.25,98.75]).tolist(),seeds=seeds)

def metrics(rows,a):
    xs=[r['arms'][a] for r in rows]
    return dict(n=len(xs),auc=mean(score(r,a) for r in rows),
        correct={str(t):sum(at(x['events'],t)==1 for x in xs) for t in (*GRID,LIMIT)},
        delivered=sum(bool(x['events']) for x in xs),tokens=sum(x['tokens'] for x in xs),
        natural=sum(x['natural'] for x in xs))

def confirm(rows,choice):
    metrics_all={a:metrics(rows,a) for a in rows[0]['arms']}
    def effect(a):
        ma,mb=metrics_all['progress'],metrics_all[a]
        return dict(estimate(rows,'progress',a),token_delta_pct=100*(ma['tokens']/mb['tokens']-1))
    out={a:effect(a) for a in metrics_all if a!='progress'}
    main=out[choice['single']]
    return dict(metrics=metrics_all,progress_minus=out,primary=choice['single'],secondary_pair=choice['pair'],
                passed=main['ci975'][0]>0,
                sources={s:estimate([x for x in rows if x['source']==s],'progress',choice['single'])
                         for s in sorted({r['source'] for r in rows})})

def collection(rows):
    def group(xs):
        pts=[p for r in xs for p in r['points']]
        for r in xs:
            curve=r['arms']['grid']
            assert sum(p['y']['charged'] for p in r['points'])+curve['natural']==curve['tokens']
            assert [p['i'] for p in r['points']]==list(range(len(r['points'])))
            for p in r['points']:
                i,x,y=p['i'],p['x'],p['y']
                assert GRID[i]<=x['elapsed']<=LIMIT and x['increment']>=0 and 0<=x['repeat4']<=1
                assert y['published']==(y['hit'] is not None)
                assert y['delta']==(y['hit']-y['prior_correct'] if y['published'] else 0)
                if y['published']:assert 0<=y['delay']<=LIMIT-x['elapsed']+1e-7
        return dict(ids=len({x['id'] for x in xs}),runs=len(xs),decisions=len(pts),
            by_mark=[sum(p['i']==i for p in pts) for i in range(len(GRID))],
            published=sum(p['y']['published'] for p in pts),
            improvements=sum(p['y']['delta']==1 for p in pts),harms=sum(p['y']['delta']==-1 for p in pts))
    return {k:group([r for r in rows if r['split']==k]) for k in ('train','valid')}
