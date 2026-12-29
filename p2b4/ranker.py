"""Causal publication policies on a stream of parsed snapshots. No ground truth."""
from collections import Counter,defaultdict
from functools import lru_cache
from math import exp,log,isfinite
import re
from p2b4.core import R,get,Path
from p2b4.numeric import number
from p2b3.select import score,features as legacy_features

JOINT=('grid','select','lite','rank','pair','vote','confidence','phase')
WITH_PROBS=('joint','rank')

def readers(a):
    return JOINT if a=='joint' else (a,)

@lru_cache(maxsize=2)
def predictors(s):
    return dict(select=get(Path('runs/p2b3')/f'{s}-model.json'),
                rank=get(R/'rank.json'),lite=get(R/'lite.json'))

def uncertainty(prob):
    """Sample rate and top-eight conditional uncertainty. Include the closing token."""
    assert prob
    lp=[];entropy=[];gaps=[];miss=[]
    for val,top in prob:
        assert len(top)==8 and isfinite(val) and all(isfinite(a) for a in top)
        assert top==sorted(top,reverse=True) and val<=top[0]+1.e-6
        p=[exp(v-top[0]) for v in top]
        total=sum(p)
        assert total*exp(top[0])<=1.05
        lp.append(val)
        entropy.append(-sum(t/total*log(t/total) for t in p if t))
        gaps.append(top[0]-top[1])
        miss.append(top[0]-val)
    mean=lambda a:sum(a)/len(a)
    return [mean(lp),lp[0],lp[-1],min(lp),sum(lp),mean(lp[:-1] or lp),mean(entropy),
            max(entropy),entropy[0],entropy[-1],mean(gaps),min(gaps),max(miss),sum(t>1e-6 for t in miss)]

def candidate(text,i,body,n,j,prob):
    val=number(text)
    if val is None:return None
    phase=body.rfind('<think>')>body.rfind('</think>')
    return dict(v=val,i=i,j=j,phase=phase,plain=text.strip()==val,size=n,
                u=uncertainty(prob) if prob else None)

# Restrict matching to short isolated scalar forms. Retain exact signs and rational equivalence.
MENTION=re.compile(r'(?<![0-9./])[-+−]?(?:\\[dt]?frac\s*(?:\{[-+]?[0-9]{1,20}\}|[0-9])\s*(?:\{[-+]?[0-9]{1,20}\}|[0-9])|[0-9]{1,20}/[0-9]{1,20}|[0-9]{1,20}(?:\.[0-9]{1,20})?|\.[0-9]{1,20})(?![0-9./])')
def evidence(body):
    tail=body[-1024:];seen=defaultdict(list)
    for m in MENTION.finditer(tail):
        v=number(m[0])
        if v is None:continue
        lead=tail[max(0,m.start()-35):m.start()].rstrip().lower()
        seen[v].append((len(tail)-m.end(),int(lead.endswith(('=',r'\approx',r'\boxed{',' is',' gives',' be'))),
                        int(lead.endswith(r'\boxed{'))))
    return seen

def lists(hist,body,with_prob):
    """One row per distinct value. Return its latest occurrence and feature vector."""
    assert hist
    new=hist[-1]
    occ=defaultdict(list)
    for g in hist:occ[g['v']].append(g)
    refs=sorted((lst[-1] for lst in occ.values()),key=lambda x:x['j'])
    seen=evidence(body)
    tail=body[-1024:]
    common=[new['i'],len(hist),len(occ),int(new['phase']),tail.count('='),tail.count(r'\boxed'),tail.count('\n')]
    def vec(c):
        v=c['v'];cs=occ[v];loc=seen[v];dist=loc[-1][0] if loc else 1025
        n=len(cs);a,b=(v.split('/') if '/' in v else (v,''))
        z=[int(v==new['v']),new['i']-c['i'],new['j']-c['j'],n,n/len(hist),cs[0]['i'],c['i'],
           c['i']-cs[0]['i'],sum(int(x['phase']) for x in cs),int(c['phase']),int(c['plain']),
           c['size'],len(v),len(a),len(b),int(bool(b)),int(v.startswith('-')),int(v=='0'),
           int(len(hist)>=2 and hist[-2]['v']==v),int(n>1 and cs[-2]['i']==c['i']-1),
           len(loc),dist,sum(x[0]<128 for x in loc),sum(x[1] for x in loc),sum(x[2] for x in loc),
           int(bool(loc) and loc[-1][1]),int(bool(loc) and loc[-1][2])]
        if with_prob:
            assert c['u'] is not None
            z+=c['u']+[max(x['u'][0] for x in cs),min(x['u'][6] for x in cs),sum(x['u'][0] for x in cs)/n]
        return z
    rows=[vec(c) for c in refs]
    # Differences against the latest candidate contextualize stronger/weaker support.
    return [(c,common+z+[a-b for a,b in zip(z,rows[-1],strict=True)]) for c,z in zip(refs,rows,strict=True)]

def ranked(hist,body,model,prob):
    if len({c['v'] for c in hist})==1:return [(hist[-1],0.)]
    return [(c,score(model,x)) for c,x in lists(hist,body,prob)]

class Decision:
    """A return value of -1 means no update. Other values reference already observed proposals."""
    def __init__(self,arms,models):
        self.arms=arms;self.models=models;self.hist=[];self.old={}
    def accept(self,c,body):
        self.hist.append(c)
        out={};hist=self.hist;full=None
        for a in self.arms:
            old=self.old.get(a)
            pick=c
            if a in ('rank','lite'):
                z=ranked(hist,body,self.models[a],a=='rank')
                if a=='rank':full=z
                pick=max(z,key=lambda p:(p[1],p[0]['j']))[0]
            elif a=='pair':
                if full is None:full=ranked(hist,body,self.models['rank'],True)
                z=[p for p in full if old is None or p[0]['v'] in (old['v'],c['v'])]
                pick=max(z,key=lambda p:(p[1],p[0]['j']))[0]
            elif a=='phase':
                if not c['phase'] and old is not None:pick=None
            elif a=='select':
                if old and c['v']!=old['v'] and score(self.models['select'],legacy_features(hist,old,body))<=0:pick=None
            elif a=='vote':
                counts=Counter(x['v'] for x in hist)
                if old and counts[c['v']]<counts[old['v']]:pick=None
            elif a=='confidence':
                if old and c['v']!=old['v'] and c['u'][0]<old['u'][0]:pick=None
            else:assert a in ('grid','repeat','guard7','fallback')
            if pick is None or (old and pick['j']==old['j']):
                out[a]=-1
            else:
                out[a]=pick['j'];self.old[a]=pick
        return out
