"""Original-machine audit. Confirmation labels stay closed through the end of both runs."""
from p2b4.core import *
from p2b4.gate import complete,pack
from p2b4.check import validate
from p2b4.numeric import number
from p0g.score import canonical as conservative
from collections import Counter
from fractions import Fraction
from decimal import Decimal
from functools import lru_cache
import re

@lru_cache(maxsize=1)
def labels():
    assert all(complete(s,'confirm') for s in MODELS)
    meta=get(R/'manifest.json')['splits']['confirm']
    loc=STATE/'confirm-labels.json'
    assert checksum(loc)==meta['sha256']['labels']
    y=get(loc);src={k:s for k,s,_ in meta['order']}
    assert set(src)==set(y) and len(y)==1920 and all(str(Fraction(v))==v for v in y.values())
    for frac in (True,False):
        assert Counter(src[k] for k,x in y.items() if ('/' in x)==frac)=={'cn_k12':768,'olympiads':192}
    return y,src

def parse_check(t):
    """Verify every positive scalar parse by independent decimal/ratio arithmetic."""
    if not t:return None
    v=number(t)
    if v is None:return None
    s=t.strip().strip('$').strip().replace('−','-')
    if s.startswith(r'\(') and s.endswith(r'\)'):s=s[2:-2]
    s=re.sub(r'\\[,;! ]|\s+','',s)
    if 'frac' in s:
        sign=-1 if s.startswith('-') else 1
        expr=s.split('frac',1)[1]
        parts=re.findall(r'\{([+-]?[0-9]+)\}|([0-9])',expr)
        a,b=[int(x or y) for x,y in parts]
        calc=Fraction(a*sign,b)
    elif '/' in s:
        a,b=s.split('/')
        calc=Fraction(int(a),int(b))
    else:calc=Fraction(Decimal(s))
    assert str(calc)==v
    return v

def drift(baseline,treatment):
    """Equality and lengths only. Do not publish content hashes of short answers."""
    a,pa=baseline;b,pb=treatment
    common=0
    for t,u in zip(a,b):
        if t!=u:break
        common+=1
    together=set(pa)&set(pb)
    return dict(shared=common,shorter=min(len(a),len(b)),identical=a==b,
                matched=len(together),same=sum(pa[i]==pb[i] for i in together),
                one_sided=len(set(pa)^set(pb)))

def replay(job):
    s,w,d=job
    y,src=labels()
    root,batches,meta=pack(s,'confirm',w,d)
    rows=[];stats=[];hashes={'complete.json':checksum(root/'complete.json')}
    for j,b in enumerate(batches):
        tmp={k:{} for k in b};items={k:dict(id=k,seed=w,source=src[k],kind='frac' if '/' in y[k] else 'int',
             cohort=8*j+((d-8+3*w)%8),arms={}) for k in b}
        for a in order(ARMS,w,d,j):
            name=f'{j}-{a}.json'
            path=root/name
            assert verified(path)
            hashes[name]=checksum(path)
            z=get(path);v=validate(s,z,b,w,d,j,a)
            req=z['requests']
            natural={r['k']:r['tokens'] for r in req.values() if r['index']==-1}
            for k in b:
                tmp[k][a]=(natural[k],{})
                items[k]['arms'][a]=dict(tokens=v['per_item'][k],main=len(natural[k]),events=[],
                    marks=[[m['t'],*m['decisions'][k]] for m in z['marks'] if k in m['decisions']])
            for e,(ts,rid,n,txt) in zip(v['records'],z['events'],strict=True):
                r=req[rid];k=r['k'];val=parse_check(txt)
                assert (val is None)==(e['v']==-1)
                items[k]['arms'][a]['events'].append(dict(e,y=int(val==y[k]),alt=int(conservative(txt)==y[k])))
                if e['i']>=0 and val is not None:tmp[k][a][1][e['i']]=val
            for k in b:
                series=items[k]['arms'][a]['events']
                pos=3 if a=='joint' else 0
                last=next((e['d'][pos] for e in reversed(series) if e['d'][pos]!=-1),-1)
                assert (last>=0)==(k in z['final'])
                if last>=0:assert series[last]['y']==int(parse_check(z['final'][k])==y[k])
            stats.append(dict(arm=a,chunk=j,n=len(b),requests=len(req),events=v['events'],charged=v['tokens'],
                prompt=sum(r['prompt'] for r in req.values()),cached=sum(r['cached'] or 0 for r in req.values()),
                cancelled=sum(len(r['tokens']) for r in req.values() if r['finish']=='cancel'),
                seconds=z['seconds'],encoded=z['encoded'],cut=z['cut'],overrun=max(0,z['seconds']-LIMIT),
                peak=z['peak'],counts=v['counts'],marks=[m['t'] for m in z['marks']]))
        for k in b:
            items[k]['drift']={a:drift(tmp[k]['grid'],tmp[k][a]) for a in ('repeat','select','lite','rank','joint')}
            rows.append(items[k])
    return dict(stage=s,seed=w,die=d,rows=rows,stats=stats,hashes=hashes)
