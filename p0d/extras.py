"""Exploratory controls, kept separate from the predeclared comparison."""
from statistics import mean,median
from collections import Counter
from p0d.common import *
from p0d.report import pair,split_counts
from p0d.verify import decode,cue

def analyze(rows):
    subset={k:v.copy() for k,v in rows.items() if v['eligible']}
    summary={}
    for cache in ['hot','cold']:
        a=cache+'-early'
        alt=cache+'-candidate-only'
        durs=[]; wall=[];raw=[]
        for d in DIES:
            tr=get(R/str(d)/(a+'.json'))
            t=tr['early_published']
            durs.append(t)
            wall.append(t+tr['prewarm'])
            for k,v in tr['parts']['short']['rows'].items():
                row=subset[k];truth=row['y']
                pred=row[a]['candidate'] if t<=CLOCK else None
                hit=pred==truth
                row[alt]=dict(hit=int(hit),strict=int(hit and v['finish']=='stop'),pred=pred,used=len(cue)+len(v['tokens']))
                raw.append(row[alt])
        ref=cache+'-rewind'
        direct=cache+'-direct'
        shared=[v for v in subset.values() if v[ref]['issued']]
        counts=Counter(x['y'] for x in subset.values())
        out=dict(n=len(raw),correct=sum(v['hit'] for v in raw),strict=sum(v['strict'] for v in raw),
                 parsed=sum(v['pred'] is not None for v in raw),charged=sum(v['used'] for v in raw),
                 ready_s=durs,ready_including_prewarm_s=wall,
                 early_vs_candidate=pair(subset,a,alt),rewind_vs_candidate=pair(subset,ref,alt),
                 candidate_vs_direct=pair(subset,alt,direct),
                 shared_candidates=len(shared),
                 equal_answers=sum(x[alt]['pred']==x[ref]['candidate'] for x in shared),
                 best_constant=list(counts.most_common(1)[0]))
        summary[cache]=out
    wins=get(R/'summary.json')['primary']['eligible']['win_ids']
    losses=get(R/'summary.json')['primary']['eligible']['loss_ids']
    split={}
    for low,high in [(0,10),(10,100),(100,10**7)]:
        keys=[k for k,v in subset.items() if low<=abs(int(v['y']))<high]
        split[str(low)]=dict(n=len(keys),wins=len(set(wins)&set(keys)),losses=len(set(losses)&set(keys)),
            by_cell={a:sum(subset[k][a]['hit'] for k in keys) for a in CELLS})
    summary['magnitude']=split
    errors={}
    for k in wins+losses:
        v=subset[k]
        errors[k]=dict(y=v['y'],source=v['source'],domain=v['domain'],die=v['die'],
            predictions={c:v[c]['pred'] for c in CELLS},origins={c:v[c]['selected'] for c in CELLS})
    return dict(short_control=summary,discordant=errors)

def audit(write=False):
    table=analyze(get(R/'scored.json'))
    f=R/'exploratory.json'
    if write and not f.exists():save(f,table)
    assert get(f)==table
    print('PASS candidate-only outcomes and discordant-question provenance')
if __name__=='__main__':
    import sys
    audit('--write' in sys.argv)
