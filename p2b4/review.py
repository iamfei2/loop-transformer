"""Independently recover policy decisions from per-event evidence, also on the public archive."""
from collections import Counter
from math import isfinite,log
from p2b4.core import *
from p2b4.ranker import JOINT,WITH_PROBS,lists,legacy_features,predictors,uncertainty
from p2b4.numeric import number

def channels(a):
    if a=='joint':return JOINT
    return (a,)

def replayable(a):
    extra=('rank','pair','confidence') if a in WITH_PROBS else ()
    return ('raw','grid','select','lite','vote','phase',*extra)

class Replay:
    """Source index -1 holds the previous value. Natural publications take precedence."""
    def __init__(self,probs):
        self.probs=probs
        self.last={};self.obs=[];self.live={};self.votes=Counter()
        self.done=False
    def append(self,e):
        j=len(self.obs)
        v=e['v'];i=e['i']
        assert type(v)==int and v>=-1
        self.obs.append(e)
        methods=replayable('rank' if self.probs else 'grid')
        if i<0 or v<0:
            assert not self.done or i<0
            if i<0:self.done=True
            assert not e['l'] and not e['r'] and e['m'] is None
            return {k:j if i<0 or k=='raw' else -1 for k in methods}
        assert not self.done
        assert v in self.last or v==len(self.last)
        self.votes[v]+=1;self.last[v]=j
        idx=sorted(self.last.values())
        assert len(e['l'])==len(idx) and len(e['r'])==(len(idx) if self.probs else 0)
        assert all(isfinite(x) for x in e['l']+e['r'])
        prev=self.live.get('select')
        diff=prev is not None and self.obs[prev]['v']!=v
        assert (e['m'] is not None)==diff
        if diff:assert isfinite(e['m'])
        proposal={}
        for k in methods:
            old=self.live.get(k)
            u=self.obs[old]['v'] if old is not None else None
            target=j
            if k in ('lite','rank','pair'):
                table=dict(zip(idx,e['l' if k=='lite' else 'r'],strict=True))
                keys=idx if k!='pair' else [h for h in idx if self.obs[h]['v'] in (v,u)]
                target=max(keys,key=lambda h:(table[h],h))
            elif k=='select' and diff and e['m']<=0:target=old
            elif k=='vote' and self.votes[v]<self.votes[u]:target=old
            elif k=='confidence' and u is not None and u!=v and e['p']<self.obs[old]['p']:target=old
            elif k=='phase' and u is not None and not e['in']:target=old
            proposal[k]=-1 if target==old else target
            self.live[k]=target
        return proposal

def tree_value(tree,x):
    if isinstance(tree,float):return tree
    j,t,a,b=tree
    return tree_value(a if x[j]<=t else b,x)

def output(model,x):
    val=model['base']
    for tree in model['trees']:val+=tree_value(tree,x)
    return val

def reconstruct(s,a,z):
    req=z['requests'];models=predictors(s)
    probs=a in WITH_PROBS
    nat={r['k']:r['tokens'] for r in req.values() if r['index']==-1}
    for r in req.values():
        assert len(r['prob'])==(len(r['tokens']) if probs and r['index']>=0 else 0)
        for lp,top in r['prob']:
            assert len(top)==8 and all(math.isfinite(x) for x in top)
            assert math.isfinite(lp) and lp<=top[0]+1e-6 and top==sorted(top,reverse=True)
            assert 0<sum(math.exp(x) for x in top)<=1.05
    codes={k:{} for k in nat};seen={k:[] for k in nat};replay={k:Replay(probs) for k in nat}
    primary='rank' if a=='joint' else a
    selected={};original={k:[] for k in nat};records=[]
    for no,((t,rid,n,p),(start,dec)) in enumerate(zip(z['events'],z['choices'],strict=True)):
        r=req[rid];k=r['k'];i=r['index']
        assert r['admit']<=start<=t and list(dec)==list(channels(a))
        j=len(original[k]);original[k].append(p)
        v=number(p)
        code=codes[k].setdefault(v,len(codes[k])) if v is not None else -1
        body=pre(s)+decode(s,nat[k][:r['prefix_n']]) if i>=0 else ''
        phase='<think>' in body.rsplit('</think>',1)[-1]
        u=uncertainty(r['prob']) if r['prob'] else None
        e=dict(t=t,i=i,v=code,ms=(t-start)*1e3,m=None,l=[],r=[],p=u[0] if u else None,h=u[6] if u else None)
        e['in']=bool(i>=0 and phase)
        b=replay[k]
        if i>=0 and v is not None:
            hist=seen[k]
            c=dict(v=v,i=i,j=j,phase=phase,plain=v==p.strip(),size=n,u=u)
            prev=b.live.get('select')
            hist.append(c)
            if prev is not None:
                old=next(g for g in hist if g['j']==prev)
                if old['v']!=v:e['m']=output(models['select'],legacy_features(hist,old,body))
            for name,key in [('lite','l'),('rank','r')]:
                if key=='r' and not probs:continue
                if len({c['v'] for c in hist})==1:e[key]=[0.]
                else:e[key]=[output(models[name],x) for _,x in lists(hist,body,key=='r')]
        refs=b.append(e)
        for arm,loc in dec.items():
            assert type(loc)==int and -1<=loc<=j
            assert loc==refs.get(arm,refs['grid']),(arm,loc,refs)
        if dec[primary]>=0:selected[no]=original[k][dec[primary]]
        records.append(dict(e,d=list(dec.values())))
    return selected,records
