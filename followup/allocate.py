"""Decide using only observed (parsed prediction, generated length) pairs."""
from collections import Counter,defaultdict
import heapq,random
from bisect import bisect_right

METHODS=('uniform','random','margin','repair','length_margin','retry_stop','calibrated','calibrated_token')
def vote(seq):
    top=Counter(v for v,_ in seq if v is not None).most_common(2)
    return top[0][0] if top else None
def state(seq):
    top=Counter(v for v,_ in seq if v is not None).most_common(2)
    diff=top[0][1]-(top[1][1] if len(top)>1 else 0) if top else -1
    return len(seq),min(3,diff),bisect_right((512,1024,2048),max(n for _,n in seq))

def fit(questions):
    sums=defaultdict(lambda:[0,0,0])
    rng=random.Random(2719301)
    for gold,series in questions:
        assert len(series)==32
        for _ in range(32):
            trace=rng.sample(series,8)
            hits=[int(vote(trace[:i])==gold) for i in range(1,9)]
            for n in range(1,8):
                _,diff,bin_id=state(trace[:n])
                for a in range(1,min(8-n,2)+1):
                    net=(hits[n+a-1]-hits[n-1])/a
                    cost=sum(s[1] for s in trace[n:n+a])/a
                    for group in (bin_id,None):
                        z=sums[n,diff,group,a]
                        z[0]+=net
                        z[1]+=cost
                        z[2]+=1
    return dict(sums)
def estimate(model,s,a):
    n,delta,h=s
    back=model.get((n,delta,None,a),(0,1000,1))
    v,c,count=model.get((*s,a),(0,0,0))
    return ((v+256*back[0]/back[2])/(count+256),(c+256*back[1]/back[2])/(count+256))
def allocate(tapes,budget,method,model,seed=71983):
    """One lookahead-free allocation. Unseen tokens are fetched only on commit."""
    assert method in METHODS and 1<=budget<=8
    rng=random.Random(seed)
    tie=list(range(len(tapes)))
    rng.shuffle(tie)
    tickets=None
    if method=='random':
        slots=list(range(7*len(tapes)))
        rng.shuffle(slots)
        tickets=[sorted(slots[i*7:(i+1)*7]) for i in range(len(tapes))]
    observed=[[] for _ in tapes]
    left=budget*len(tapes)
    queue=[]
    def offer(i,only_one=False):
        seen=observed[i]
        n=len(seen)
        if n>=8:return
        a=1
        if method=='uniform':score=-n
        elif method=='random':score=-tickets[i][n-1]
        else:
            s=state(seen)
            delta,h=s[1:]
            if method=='margin':score=-delta
            elif method=='repair':score=int(delta<0)
            elif method=='length_margin':score=(-delta,h)
            elif method=='retry_stop':
                if delta>=0:return
                score=0
            else:
                options=[]
                for width in range(1,1+min(1 if only_one else 2,8-n)):
                    gain,cost=estimate(model,s,width)
                    options.append((gain if method=='calibrated' else gain/cost,-width))
                score,neg=max(options)
                a=-neg
        # Descending utility, lower usage first. Fixed tie order across methods.
        if isinstance(score,tuple):key=tuple(-x for x in score)
        else:key=(-score,)
        heapq.heappush(queue,(key,n,tie[i],i,a))
    def commit(i,a):
        nonlocal left
        assert 1<=a<=left
        for _ in range(a):observed[i].append(tapes[i][len(observed[i])])
        left-=a
        offer(i)
    for i in range(len(tapes)):commit(i,1)
    while left and queue:
        _,n,_,i,a=heapq.heappop(queue)
        assert n==len(observed[i])
        if a>left:offer(i,True)
        else:commit(i,a)
    assert left==0 or method=='retry_stop'
    return [len(x) for x in observed]
