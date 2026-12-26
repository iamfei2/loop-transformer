"""Paired sensitivity checks. No model inference, no extra tuning."""
from collections import Counter
from p0c.core import DIES,get,save,R,inherited
from p0c.confirm import S
from p0c.results import metrics,pair
from p0c.replication import evaluate,audit_decisions

def decisions(folder):
    # P0-C2 sampled a short branch directly. P0-C used the first 42 generated tokens.
    old=folder==R
    records=get(folder/'scored.json')
    out={}
    for d in DIES:
        p=folder/str(d)
        init=get(p/'initial.json')['rows']
        if old:init.update(inherited(d))
        cue=get(p/'smoke.json')['cue']
        con=get(p/'continue.json')['rows']
        raw=get(p/('finish.json' if old else 'candidate.json'))['rows']
        for k,x in raw.items():
            y=records[k]['y']
            n=64-len(cue)
            if len(x['tokens'])>n:
                x=dict(x,tokens=x['tokens'][:n],logp=x['logp'][:n],finish='length')
            v=evaluate(k,init[k],x,con[k],y,cue)
            audit_decisions(v,init[k],x,con[k],cue)
            if old:
                for a in ('gate','candidate','fallback'):
                    assert all(v['actions'][a][b]==records[k]['extra'][a][b] for b in ('hit','pred','used'))
            else:
                assert v['actions']==records[k]['actions']
            v['split']=records[k]['split'] if old else 'holdout'
            out[k]=v
    return {k:out[k] for k in records if k in out}

def analyze(rows):
    ids=list(rows)
    base=[v['actions']['continue'] for v in rows.values()]
    out={}
    for a in ('continue','candidate','fallback','gate','reserve'):
        cur=[v['actions'][a] for v in rows.values()]
        strict=lambda group:[dict(hit=int(x['hit'] and not x['cut'])) for x in group]
        wins=[k for k,x,y in zip(ids,cur,base) if x['hit']>y['hit']]
        losses=[k for k,x,y in zip(ids,cur,base) if x['hit']<y['hit']]
        out[a]=dict(stats=metrics(cur),paired=pair(cur,base),wins=wins,losses=losses,
                   strict_pair=pair(strict(cur),strict(base)),
                   issued_candidate=len(ids) if a in ('candidate','fallback','gate') else
                       sum(x.get('selected')=='candidate' for x in cur),
                   from_missing=sum(rows[k]['actions']['continue']['pred'] is None for k in wins),
                   win_subjects=dict(Counter(k.split('/')[0] for k in wins)),
                   candidate_correct=sum(x['hit'] for x in cur if a=='candidate' or x.get('selected')=='candidate'))
    out['confidence']={}
    for name,test in [('high',lambda p:p is not None and p>=.8),('low',lambda p:p is not None and p<.8),('no_score',lambda p:p is None)]:
        band=[x['actions']['candidate'] for x in rows.values() if test(x['confidence'])]
        out['confidence'][name]=metrics(band)
    return out
def run(write=False):
    first=decisions(R)
    out={split:analyze({k:x for k,x in first.items() if x['split']==split}) for split in ('fresh','dev')}
    out['holdout']=analyze(decisions(S))
    p=S/'sensitivity.json'
    if write and not p.exists():save(p,out)
    assert get(p)==out
    print('PASS early-stop, reserve and candidate provenance checks')
if __name__=='__main__':
    import sys
    run('--write' in sys.argv)
