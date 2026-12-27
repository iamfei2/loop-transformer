"""Conservative exact matching; never execute model output."""
import re
from fractions import Fraction
from p0f.analysis import cluster,compare,at,auc
from statistics import mean
from p0g.core import TIMES,PLAN
LIVE=('direct','short','once','mid','progress','dense','stale')
def canonical(x):
    if x is None:return None
    s=str(x).strip().strip('$').strip()
    if s.startswith(r'\(') and s.endswith(r'\)'):s=s[2:-2]
    if s.startswith(r'\boxed{') and s.endswith('}'):s=s[7:-1]
    s=re.sub(r'\\(?:left|right)\b|\\[,;! ]|\s+','',s).replace('−','-')
    s=s.replace(r'\dfrac',r'\frac').replace(r'\tfrac',r'\frac')
    if not s:return None
    if len(s)<128:
        if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',s):
            return str(Fraction(s))
        m=re.fullmatch(r'([+-]?)\\frac\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}',s)
        if m and int(m[3]):
            return str(Fraction(int(m[2])*(-1 if m[1]=='-' else 1),int(m[3])))
    return s

def summary(rows):
    active=[x for x in rows if x['trigger']]
    n=len(rows)
    initial=sum(x['initial']==x['gold'] for x in rows)
    out=dict(n=n,ids=len({x['id'] for x in rows}),initial=initial,trigger=len(active),
             open_think=sum(x['thinking'] for x in active),arms={},effects={})
    if not active:return out
    def curve(r,a):return r['arms'][a]['events']
    def point(r,a,t=64):return at(curve(r,a),t)==r['gold']
    for a in PLAN:
        v=dict(charged=sum(r['arms'][a]['tokens'] for r in active),
               natural=sum(r['arms'][a]['natural'] for r in active),
               delivered=sum(bool(curve(r,a)) for r in active),
               final=sum(point(r,a) for r in active))
        if a in LIVE:
            v['correct']=[sum(point(r,a,t) for r in active) for t in TIMES]
            v['auc']=mean(auc(curve(r,a),r['gold']) for r in active)
            v['all_auc']=(initial+v['auc']*len(active))/n
        out['arms'][a]=v
    for a,b in [('progress','once'),('progress','stale'),('progress','mid'),('dense','progress'),('mid','once')]:
        def diff(r):
            return auc(curve(r,a),r['gold'])-auc(curve(r,b),r['gold']) if r['trigger'] else 0.
        out['effects'][a+'-'+b]=dict(all=cluster([(r['id'],diff(r)) for r in rows]),
            triggered=cluster([(r['id'],diff(r)) for r in active]),
            seeds=[mean(diff(r) for r in rows if r['seed']==w)*100 for w in range(3)])
    out['paired']={}
    for a,b,t in [('progress','once',64),('cut_progress','cut_once',64)]+[
        (x+str(t),y+str(t) if y=='known' else y,t) for t in (16,32,64) for x,y in [('cal','known'),('cal','progress')]]:
        out['paired'][a+'-'+b]=[compare([point(r,a,t) for r in active if r['seed']==w],
                    [point(r,b,t) for r in active if r['seed']==w]) for w in range(3)]
    return out
