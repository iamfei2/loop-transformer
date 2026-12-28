"""Causal candidate features and per-trajectory publication policy. No labels or lookahead."""
import math,re
from collections import Counter
from p0g.score import canonical

def integer(text):
    v=canonical(text)
    return v if re.fullmatch(r'-?[0-9]+',v or '') else None

def info(text,i,body,size):
    v=integer(text)
    if v is None:return None
    phase=body.rfind('<think>')>body.rfind('</think>')
    return dict(v=v,i=i,phase=phase,size=size,plain=text.strip()==v)

def features(hist,old,body):
    # hist contains all valid snapshot candidates up to and including the challenger.
    new=hist[-1];counts=Counter(c['v'] for c in hist)
    tail=body[-512:]
    def describe(c):
        value=c['v']
        loc=[m.start() for m in re.finditer(r'(?<![0-9.])'+re.escape(value)+r'(?![0-9.])',tail)]
        return [counts[value],counts[value]/len(hist),int(c['phase']),new['i']-c['i'],
                len(value),int(value.startswith('-')),int(value=='0'),c['size'],int(c['plain']),
                len(loc),len(tail)-loc[-1] if loc else 513,
                int(any(tail[:j].rstrip().endswith(('=','is',r'\boxed{')) for j in loc))]
    a,b=describe(new),describe(old)
    return [new['i'],len(hist),len(counts),int(hist[-2]['v']==new['v']),
            int(hist[-2]['v']==old['v']),tail.count(r'\boxed'),tail.count('=')]+a+b+[x-y for x,y in zip(a,b)]

def score(model,x):
    result=model['base']
    for tree in model['trees']:
        p=tree
        while isinstance(p,list):
            j,v,left,right=p
            p=left if x[j]<=v else right
        result+=p
    return result

def policy(a,hist,old,body,model=None):
    """Accept or preserve. Repetitions count as votes even if previously rejected."""
    new=hist[-1]
    if old is None or new['v']==old['v']:return True
    if a=='vote':
        c=Counter(r['v'] for r in hist)
        return c[new['v']]>=c[old['v']]
    if a=='select':return score(model,features(hist,old,body))>0
    if a=='confidence':return new['logp']>=old['logp']
    assert a in ('grid','guard7','fallback')
    return True
