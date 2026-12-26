"""Interrupt a sequential policy at a fixed token cap. No access to the next length."""
from followup.replay import *
class Cutoff(Exception):pass
class Tape:
    def __init__(self,row,meter):
        self.data=row
        self.meter=meter
        self.n=0
    def __getitem__(self,i):
        assert i==self.n
        if not self.meter['left']:raise Cutoff
        pred,length=self.data[i]
        if length>self.meter['left']:
            self.meter['partial']=self.meter['left']
            self.meter['left']=0
            raise Cutoff
        self.meter['left']-=length
        self.n+=1
        return pred,length
def run(tapes,gold,model,cap,method,seed=71983):
    meter=dict(left=cap,partial=0)
    seen=[Tape(row,meter) for row in tapes]
    try:allocate(seen,8,method,model,seed)
    except Cutoff:pass
    counts=[t.n for t in seen]
    pred=[vote(t.data[:t.n]) for t in seen]
    hits=[int(a==y) for a,y in zip(pred,gold)]
    used=cap-meter['left']
    assert sum(sum(l for _,l in t.data[:t.n]) for t in seen)+meter['partial']==used
    assert min(counts)>=1 and max(counts)<=8
    return dict(correct=sum(hits),generated=sum(counts),unanswered=pred.count(None),tokens=used,
                unfinished_tokens=meter['partial'],hits=hits,counts=counts)
def replay_tokens(rows,model,k,shuffle=0):
    ids,levels,golds,raw=zip(*rows)
    rng=random.Random(190170+shuffle)
    tapes=[rng.sample(t,len(t)) if shuffle else t for t in raw]
    cap=sum(sum(l for _,l in t[:k]) for t in tapes)
    raw={m:run(tapes,golds,model,cap,m,71983+shuffle) for m in METHODS}
    assert raw['uniform']['counts']==[k]*len(ids)
    if shuffle:return {m:s['correct'] for m,s in raw.items()}
    for m,x in raw.items():
        x['vs_uniform']=compare(x['hits'],raw['uniform']['hits'])
        x['by_level']={str(l):sum(a for a,b in zip(x['hits'],levels) if b==l) for l in sorted(set(levels))}
    return dict(ids=ids,cap=cap,metrics=raw)
def export_tokens(name,rows,model):
    result={}
    for k in (2,4):
        x=replay_tokens(rows,model,k)
        print(name,k,x['cap'],{s:(v['correct'],v['generated'],v['tokens']) for s,v in x['metrics'].items()})
        p=[replay_tokens(rows,model,k,i) for i in range(1,33)]
        x.update(permutations=p,perm_mean={s:mean(a[s] for a in p) for s in METHODS})
        print(x['perm_mean'])
        result[str(k)]=x
    dump(ROOT/(name+'-tokens.json'),result)
if __name__=='__main__':
    test=run([[('2',3),('2',10)]*4],['2'],{},8,'uniform')
    assert test['unfinished_tokens']==5 and test['tokens']==8 and test['generated']==1
    model=fit([(y,tape) for _,_,y,tape in old('calib')])
    if '--pilot' in sys.argv:export_tokens('pilot',old('pilot'),model)
    else:export_tokens('hard',hard(),model)
