"""Read-only paired curve analysis. Only use events published on or before the query time."""
import gzip,itertools,math,os
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from p0f.core import *
from p0f.check import validate,initial_block
from p0f.prepare import SOURCES

BASES=['direct','short','once','progress','mid','stale','dense','selective','cold_once','cold_progress']
ALL=list(PLAN)+['selective']
def trace(events,select=False):
    # A missing/invalid answer never changes the current state.
    out=[];prev=None;current=None
    for t,p,idx in events:
        if not select or current is None or idx<0 or prev==p:
            current=p
            out.append((t,p,idx))
        if idx>=0:prev=p
    return out

def at(log,t):
    return next((x[1] for x in reversed(log) if x[0]<=t),None)
def auc(log,y):
    score=0.
    for i,(t,p,_) in enumerate(log):
        end=log[i+1][0] if i+1<len(log) else 64.
        if p==y:score+=max(0.,min(end,64.)-max(2.,t))
    return score/62.

def record(z,block,panel,charges):
    a=z['arm'];d=z['die'];t=z['limit']
    updates=defaultdict(list);cost=Counter()
    req=z['requests']
    for ts,rid,n,p in z['events']:
        r=req[rid];updates[r['k']].append([ts,p,r['index']])
    for r in req.values():cost[r['k']]+=len(r['tokens'])+22*(r['index']>=0)
    assert sum(cost.values())==charges
    stat=dict(arm=a,die=d,chunk=z['chunk'],limit=t,n=len(panel),requests=len(req),overhang=max(0.,z['seconds']-t),
        seconds=z['seconds'],prewarm=z['prewarm'],charged=charges,prompt=0,cached=0,
        natural=0,short=0,short_n=0,cancelled=0,cancel_tokens=0,late=0,refresh=[])
    for row in req.values():
        stat['prompt']+=row['prompt'];stat['cached']+=row['cached'] or 0
        stat['natural' if row['index']<0 else 'short']+=len(row['tokens'])
        stat['short_n']+=row['index']>=0
        if row['finish'] in ('cancel','known'):
            stat['cancelled']+=1;stat['cancel_tokens']+=len(row['tokens'])
        for i,n in row['spans']:
            if z['steps'][i+n-1]>t:stat['late']+=sum(x>t for x in z['steps'][i:i+n])
    for m in z['marks']:
        i=m['index'];rr=[r for r in req.values() if r['index']==i]
        if not rr:continue
        finish=[z['steps'][r['exit']-1] for r in rr if r['exit']>r['enter']]
        stat['refresh'].append(dict(at=m['t'],scheduled=m['scheduled'],n=len(rr),
          prompt=sum(r['prompt'] for r in rr),cached=sum(r['cached'] or 0 for r in rr),
          duration=max(finish+[m['t']])-m['t'],tokens=sum(22+len(r['tokens']) for r in rr)))
    for k in panel:
        entry=block[k]
        assert at(updates[k],t)==z['final'].get(k)
        entry['arms'][a]=dict(events=updates[k],tokens=cost[k])
        if a=='progress':entry['arms']['selective']=dict(events=trace(updates[k],select=True),tokens=cost[k])
    return stat

def block_score(w,d,qs,y,load):
    rows=initial_block(w,d,qs,load)
    gs=groups(rows)
    comp=load('complete.json')
    assert (comp['die'],comp['block'],comp['chunks'],comp['trigger'])==(d,w,len(gs),sum(map(len,gs)))
    names=['initial0.json','initial1.json']
    results={k:dict(id=k,y=y[k],seed=w//6,w=w,d=d,pred=x['parsed'],used=len(x['tokens']),
              eligible=x['finish']=='length' and x['parsed'] is None,arms={}) for k,x in rows.items()}
    stats=[]
    for j,panel in enumerate(gs):
        previous=0
        for arm in arms(w,d,j):
            name=f'{j}-{arm}.json';names.append(name)
            z=load(name)
            checks=validate(z,panel,w,d,j,arm)
            assert z['t']>=previous;previous=z['t']
            stats.append(record(z,results,panel,checks['tokens']))
    assert comp['files']==names
    assert all(set(v['arms'])==(set(ALL) if v['eligible'] else set()) for v in results.values())
    return dict(w=w,d=d,rows=list(results.values()),stats=stats)

def compress(p,obj):
    tmp=p.with_suffix('.part')
    with gzip.GzipFile(filename=str(tmp),mode='wb',compresslevel=5,mtime=0) as f:
        f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode())
    tmp.replace(p)
def unpack(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def compare(x,y):
    w=sum(a and not b for a,b in zip(x,y));l=sum(b and not a for a,b in zip(x,y))
    n=w+l
    prob=min(1.,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)
    return dict(win=w,tie=len(x)-n,loss=l,exact_p=prob)
def cluster(values,seed=85613):
    # One entry per observation, keyed by underlying question regardless of seed or die.
    grouped=defaultdict(list)
    for k,x in values:grouped[k].append(x)
    data=np.array([[sum(z),len(z)] for z in grouped.values()],dtype=float)
    rng=np.random.default_rng(seed);out=[]
    for _ in range(100):
        idx=rng.integers(len(data),size=(100,len(data)))
        drawn=data[idx].sum(axis=1)
        out.extend(100*drawn[:,0]/drawn[:,1])
    return dict(ids=len(data),n=len(values),delta_pp=100*data[:,0].sum()/data[:,1].sum(),
                ci_pp=np.percentile(out,[2.5,97.5]).tolist())

def summarize(packs,full,bootstrap=True):
    rows=[r for p in packs for r in p['rows']]
    active=[r for r in rows if r['eligible']]
    if not active:return dict(n=len(rows),eligible=0)
    initial=sum(r['pred']==r['y'] for r in rows)
    def logs(a):return [r['arms'][a]['events'] for r in active]
    def hits(a,t=64):return [at(r['arms'][a]['events'],t)==r['y'] for r in active]
    def differ(a,b):return [(r['id'],(auc(r['arms'][a]['events'],r['y'])-auc(r['arms'][b]['events'],r['y']))) for r in active]
    metrics={}
    for a in ALL:
        items=logs(a)
        m=dict(charged=sum(r['arms'][a]['tokens'] for r in active))
        if a in BASES:
            m['correct']=[sum(hits(a,t)) for t in TIMES]
            m['parsed']=[sum(at(i,t) is not None for i in items) for t in TIMES]
            m['auc']=mean(auc(i,r['y']) for i,r in zip(items,active))
            m['all_auc']=(initial+m['auc']*len(active))/len(rows)
        else:
            m.update(final_correct=sum(hits(a)),final_parsed=sum(bool(i) for i in items))
        metrics[a]=m
    comparisons={}
    for a,b in [('progress','once'),('progress','stale'),('progress','mid'),('dense','progress'),
             ('selective','progress'),('cold_progress','cold_once')]:
        vals=differ(a,b)
        comparisons[a+'-'+b]=cluster(vals) if bootstrap else dict(delta_pp=100*mean(x for _,x in vals))
    p=comparisons['progress-once'];vals=differ('progress','once')
    net=[v for _,v in vals]
    per_die=[sum(x for x,r in zip(net,active) if r['d']==d) for d in DIES]
    per_group=defaultdict(float)
    for x,r in zip(net,active):per_group[(r['w']%6,(r['d']-8+3*r['seed'])%8)]+=x
    def sf(z):
        flips=np.array(list(itertools.product((-1,1),repeat=len(z)))) if len(z)<=12 else np.random.default_rng(1827).choice([-1,1],size=(20000,len(z)))
        return float(np.mean(np.abs(flips@np.array(z))>=abs(sum(z))-1.e-8))
    p.update(all_pp=sum(net)*100/len(rows),die_sums=per_die,die_flip=sf(per_die),
             cohort_flip=sf(list(per_group.values())),passed=bool(p['ci_pp'][0]>0) if full and bootstrap else None)
    by_seed={}
    for seed in sorted(set(r['seed'] for r in active)):
        idx=[i for i,r in enumerate(active) if r['seed']==seed]
        def select(a):return [v for i,v in enumerate(hits(a)) if i in keep]
        keep=set(idx)
        by_seed[str(seed)]=dict(n=len(idx),delta_pp=100*mean(net[i] for i in idx),
            at64=compare(select('progress'),select('once')),
            shock=compare(select('cut_progress'),select('cut_once')))
    known={}
    for t in (16,32,64):
        x,y,k=[sum(hits(a,t)) for a in ['once','progress',f'known{t}']]
        known[str(t)]=dict(once=x,progress=y,known=k,recovered=(y-x)/(k-x) if k>x else None)
    stats=[z for v in packs for z in v['stats']]
    for a in PLAN:
        arr=[z for z in stats if z['arm']==a]
        m=metrics[a]
        assert m['charged']==sum(z['charged'] for z in arr)
        m.update(seconds=mean(x['seconds'] for x in arr),prewarm=mean(x['prewarm'] for x in arr),
                 overhang_max=max(x['overhang'] for x in arr),late_tokens=sum(x['late'] for x in arr),
                 cancelled_tokens=sum(x['cancel_tokens'] for x in arr),n_batches=len(arr),
                 requests=sum(z['requests'] for z in arr),short_requests=sum(z['short_n'] for z in arr),
                 cache_fraction=sum(x['cached'] for x in arr)/max(1,sum(x['prompt'] for x in arr)))
    # Exploratory, within the live progress trace only. Counts transitions, not distinct IDs.
    changes={}
    for r in active:
        last=None
        for ts,pred,idx in r['arms']['progress']['events']:
            src='natural' if idx<0 else f"short_{PLAN['progress'][idx]}"
            counts=changes.setdefault(src,dict(new_right=0,new_wrong=0,repair=0,harm=0,unchanged=0))
            if last is None:key='new_right' if pred==r['y'] else 'new_wrong'
            elif pred==r['y'] and last!=r['y']:key='repair'
            elif last==r['y'] and pred!=r['y']:key='harm'
            else:key='unchanged'
            counts[key]+=1
            last=pred
    assert sum(c['new_right']+c['repair']-c['harm'] for c in changes.values())==metrics['progress']['correct'][-1]
    return dict(n=len(rows),initial=initial,eligible=len(active),arms=metrics,contrasts=comparisons,progress_changes=changes,
        by_seed=by_seed,known=known,requests=sum(z['requests'] for z in stats),batches=len(stats),
        total_charged=sum(z['charged'] for z in stats),initial_tokens=sum(r['used'] for r in rows))

if __name__=='__main__':
    assert abs(auc([(1,'1',0),(33,'2',1)],'1')-.5)<1.e-12
    assert at([(4,'7',0)],3) is None
