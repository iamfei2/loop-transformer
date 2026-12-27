"""Features are functions of the observed prefix and past publications only."""
from p2.core import pre,decode,encode,prompt
from p0g.score import canonical
import re

def features(s,ids,prev_n,mark,prior):
    tail=pre(s)+decode(s,ids)
    recent=tail[-512:]
    grams=[tuple(ids[j:j+4]) for j in range(max(0,len(ids)-259),len(ids)-3)]
    return dict(elapsed=mark['t'],tokens=len(ids),increment=len(ids)-prev_n,
        rate=len(ids)/mark['t'],active=mark['active'],
        thinking=tail.rfind('<think>')>tail.rfind('</think>'),
        math_chars=len(re.findall(r'[\d=+\-/*^]',recent)),newlines=recent.count('\n'),
        boxes=recent.count(r'\boxed'),repeat4=1-len(set(grams))/max(1,len(grams)) if grams else 0.,
        ends_line=recent.endswith('\n'),previous=len(prior),
        agree_last_two=len(prior)>1 and canonical(prior[-1][1])==canonical(prior[-2][1]),
        age=mark['t']-prior[-1][0] if prior else None)

def points(s,z,b,y):
    req=z['requests']
    nat={x['k']:x for x in req.values() if x['index']==-1}
    by_key={k:[] for k in b}
    for ts,rid,n,p in z['events']:by_key[req[rid]['k']].append((ts,p,rid))
    records={k:[] for k in b}
    for rid,x in req.items():
        i=x['index']
        if i<0:continue
        m=z['marks'][i];k=x['k'];logs=by_key[k];history=records[k]
        prior=[u for u in logs if u[0]<=m['t'] and req[u[2]]['index']<i]
        assert all(req[u[2]]['index']>=0 for u in prior)
        n=x['prefix_n']
        feat=features(s,nat[k]['tokens'][:n],history[-1]['x']['tokens'] if history else 0,m,prior)
        ev=next((u for u in logs if u[2]==rid),None)
        old=int(bool(prior) and canonical(prior[-1][1])==y[k])
        hit=int(canonical(ev[1])==y[k]) if ev else None
        cost=len(x['tokens'])+x['prompt']-n-len(encode(s,prompt(s,b[k]['q'])))
        label=dict(prior_correct=old,published=bool(ev),hit=hit,delta=hit-old if ev else 0,
                   delay=ev[0]-m['t'] if ev else None,charged=cost,uncached=x['prompt']-(x['cached'] or 0))
        history.append(dict(i=i,x=feat,y=label))
    return records
