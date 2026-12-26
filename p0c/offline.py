"""Offline replay with no outcome or future-duration access by the policy."""
from collections import Counter, defaultdict
from statistics import mean
import heapq,random,math
from p0c.core import get,save,R
from followup.replay import hard,old,compare
from followup.allocate import vote,state
from followup.token_replay import run as old_run
METHODS=('margin','stop2','stop3','stop4','one_step','bellman')
def train(calib):
    # Empirical Markov transitions. Only the original calibration set has rewards here.
    transitions=defaultdict(Counter)
    rng=random.Random(71283)
    for _,level,y,tape in calib:
        for _ in range(64):
            x=rng.sample(tape,8)
            for n in range(1,8):
                s=state(x[:n]);z=state(x[:n+1])
                reward=int(vote(x[:n+1])==y)-int(vote(x[:n])==y)
                transitions[s][z,reward,x[n][1]]+=1
    # States unseen in training use the closest observed state with the same n.
    # Missing vs valid and vote margin take priority over the length bin.
    model={}
    for s,table in transitions.items():
        total=sum(table.values())
        gain=sum(k[1]*v for k,v in table.items())/total
        cost=sum(k[2]*v for k,v in table.items())/total
        probs=defaultdict(float)
        for (z,r,l),v in table.items():probs[z]+=v/total
        model[s]=(gain,cost,probs)
    greedy={s:v[0]/v[1] for s,v in model.items()}
    def qvalue(price):
        q={}
        for s in sorted(model,reverse=True):
            gain,cost,probs=model[s]
            q[s]=gain-price*cost+sum(p*max(0,q.get(z,0)) for z,p in probs.items())
        return q
    idx={}
    for s in model:
        lo,hi=-1.0,1.0
        for _ in range(32):
            mid=(lo+hi)*.5
            if qvalue(mid)[s]>0:lo=mid
            else:hi=mid
        idx[s]=lo
    for n in range(1,8):
        for delta in (-1,0,1,2,3):
            for h in range(4):
                s=n,delta,h
                if s not in model:
                    ref=min((a for a in model if a[0]==n),key=lambda a:(abs(a[1]-delta),abs(a[2]-h),a))
                    idx[s],greedy[s]=idx[ref],greedy[ref]
    return {'one_step':greedy,'bellman':idx}
def plan(tapes,cap,method,trained,seed):
    q=[];obs=[[] for t in tapes]
    left=cap;part=0
    tie=list(range(len(tapes)));random.Random(seed).shuffle(tie)
    def ingest(i):
        nonlocal left,part
        n=len(obs[i])
        p,c=tapes[i][n]  # Environment reveals only the committed action.
        if c>left:part=left;left=0;return
        left-=c;obs[i].append((p,c))
        n+=1
        if n==8:return
        s=state(obs[i]);delta=s[1]
        if method.startswith('stop') and delta==-1 and n>=int(method[-1]):return
        score=trained[method][s] if method in trained else -delta
        heapq.heappush(q,(-score,n,tie[i],i))
    for i in range(len(obs)):ingest(i)
    assert min(map(len,obs))>=1
    while left>0 and q:
        _,n,_,i=heapq.heappop(q)
        assert n==len(obs[i]);ingest(i)
    used=sum(sum(l for p,l in s) for s in obs)
    assert used+part+left==cap
    return obs,dict(used=used+part,partial=part,unused=left)
def run(rows,trained,k,j):
    ids,_,gold,tapes=zip(*rows)
    rng=random.Random(190170+j)
    if j:tapes=[rng.sample(t,len(t)) for t in tapes]
    cap=sum(sum(l for _,l in t[:k]) for t in tapes)
    out={}
    for method in METHODS:
        obs,z=plan(tapes,cap,method,trained,71983+j)
        hits=[int(vote(t)==y) for y,t in zip(gold,obs)]
        counts=list(map(len,obs))
        if method=='margin':
            baseline=old_run(tapes,gold,{},cap,'margin',71983+j)
            assert baseline['counts']==counts and baseline['hits']==hits
        out[method]=dict(**z,correct=sum(hits),unanswered=sum(vote(t) is None for t in obs))
        if not j:
            out[method].update(hits=hits,counts=counts)
            for case in ('missing','wrong','right'):
                members=[i for i,t in enumerate(tapes) if ('missing' if t[0][0] is None else
                         'right' if t[0][0]==gold[i] else 'wrong')==case]
                out[method][case]=dict(n=len(members),correct=sum(hits[i] for i in members),
                    extra=sum(sum(l for p,l in obs[i][1:]) for i in members),probed=sum(counts[i]>1 for i in members))
            out[method]['vs_margin']=compare(hits,out['margin']['hits'])
    return out
def analyze():
    rows=hard()
    t=train(old('calib'))
    ref=get('runs/p0b/hard-tokens.json')
    out=dict(ids=[r[0] for r in rows],permutations=32,states={m:{str(k):v for k,v in b.items()} for m,b in t.items()})
    for k in (2,4):
        base=run(rows,t,k,0)
        assert base['margin']['counts']==ref[str(k)]['metrics']['margin']['counts']
        alt=[run(rows,t,k,j) for j in range(1,33)]
        assert all(v['margin']['correct']==w['margin'] for v,w in zip(alt,ref[str(k)]['permutations'],strict=True))
        out[str(k)]=dict(primary=base,reorder=alt)
        for m,x in base.items():
            a=[z[m]['correct'] for z in alt]
            b=[z['margin']['correct'] for z in alt]
            x['reorder_mean']=mean(a)
            x['wins_ties_losses']=[sum(a1>b1 for a1,b1 in zip(a,b)),sum(a1==b1 for a1,b1 in zip(a,b)),sum(a1<b1 for a1,b1 in zip(a,b))]
            print(k,m,x['correct'],x['missing'],x['used'],x['vs_margin']['w'],x['vs_margin']['l'],round(mean(a),3),x['wins_ties_losses'],x['wrong'])
    out['decay']=[]
    for n in range(1,8):
        subset=[(y,t[n][0]) for _,_,y,t in rows if vote(t[:n]) is None]
        out['decay'].append([n,len(subset),sum(p is not None for _,p in subset),sum(y==p for y,p in subset)])
    out['never_parsed']=[sum(vote(t) is None for _,_,_,t in rows),sum(sum(l for _,l in t) for _,_,_,t in rows if vote(t) is None)]
    return out
if __name__=='__main__':save(R/'offline.json',analyze())
