"""Independently replay the decisions from token prefixes and recorded proposals."""
from p2b3.core import *
from p2b3.select import features
from p0g.score import canonical
from collections import Counter,defaultdict
import re

def leaf(tree,x):
    if isinstance(tree,float):return tree
    j,cut,lo,hi=tree
    return leaf(hi if x[j]>cut else lo,x)

def decisions(s,a,z):
    req=z['requests']
    nat={v['k']:v['tokens'] for v in req.values() if v['index']==-1}
    old={};seen=defaultdict(list);accepted=[]
    model=get(R/f'{s}-model.json') if a=='select' else None
    assert all(len(v['prob'])==(len(v['tokens']) if a=='confidence' and v['index']>=0 else 0) for v in req.values())
    for no,((ts,rid,n,p),(start,avg,h)) in enumerate(zip(z['events'],z['review'],strict=True)):
        v=req[rid];k=v['k'];i=v['index']
        assert v['admit']<=start<=ts
        if a=='confidence' and i>=0:
            ent=0.
            for lp,top in v['prob']:
                assert len(top)==8 and sorted(top,reverse=True)==top and math.isfinite(lp)
                weights=[math.exp(x) for x in top]
                total=sum(weights)
                assert 0<total<=1.05 and lp<=.01
                ent-=sum((w/total)*math.log(w/total) for w in weights if w>0)
            assert abs(h-ent/n)<1e-6 and abs(avg-sum(r[0] for r in v['prob'])/n)<1e-6
        else:assert avg is None and h is None
        if i==-1 or a=='raw':
            accepted.append(no)
            continue
        val=canonical(p)
        if not re.fullmatch(r'-?[0-9]+',val or ''):continue
        body=pre(s)+decode(s,nat[k][:v['prefix_n']]) if a=='select' else ''
        c=dict(v=val,i=i,phase='<think>' in body.rsplit('</think>',1)[-1],size=n,plain=p.strip()==val,logp=avg)
        hist=seen[k];hist.append(c)
        take=True
        if k in old and old[k]['v']!=val:
            o=old[k]
            if a=='vote':
                counts=Counter(x['v'] for x in hist)
                take=counts[val]>=counts[o['v']]
            elif a=='confidence':take=avg>=o['logp']
            elif a=='select':
                x=features(hist,o,body)
                value=model['base']
                for tree in model['trees']:value+=leaf(tree,x)
                take=value>0
        if take:
            accepted.append(no);old[k]=c
    assert accepted==z['accepted']
    return accepted
