"""Descriptive accounting. A same-step refill does not identify a causal effect."""
from collections import Counter
from p0e.core import *
def flow(z,keys):
    nat=z['parts']['natural']['rows']
    pool=[k for k in keys if k not in z['skipped']]
    assert list(nat)==pool[:len(nat)]
    enters=Counter(v['enter'] for v in nat.values() if v['enter'])
    exits=Counter(v['exit'] for v in nat.values())
    forced=Counter(v['exit'] for v in nat.values() if v['finish']=='repeat')
    assert enters<=exits
    lower=upper=0
    for step,n in forced.items():
        upper+=min(n,enters[step]);lower+=max(0,enters[step]-(exits[step]-n))
    return dict(queued_at_start=max(0,len(pool)-24),initial_admit=sum(v['enter']==0 for v in nat.values()),
           natural=len(nat),refilled=sum(enters.values()),never_admitted=len(pool)-len(nat),
           stopped_on_repeat=sum(forced.values()),matched_min=lower,matched_max=upper,
           ended_with_no_waiter=sum(n for step,n in forced.items() if not enters[step]))
def study(rows):
    out={}
    for t in BUDGETS:
        panel={}
        strata={'backlog':[],'no_backlog':[]}
        for d in DIES:
            keys=[k for k,r in rows.items() if r['eligible'] and r['die']==d]
            panel[str(d)]={m:flow(get(E/str(d)/f'{m}-{t}.json'),keys) for m in ['fifo','repeat','random','live']}
            kind='backlog' if panel[str(d)]['repeat']['queued_at_start'] else 'no_backlog'
            strata[kind].extend(keys)
        totals={}
        for m in ['fifo','repeat','random','live']:
            names=panel['8'][m].keys()
            totals[m]={j:sum(x[m][j] for x in panel.values()) for j in names}
        grouped={}
        for k,ks in strata.items():
            grouped[k]=dict(n=len(ks),dies=sorted({rows[i]['die'] for i in ks}),
                scores={m:sum(rows[i][f'{m}-{t}']['hit'] for i in ks) for m in METHODS})
        out[str(t)]=dict(dies=panel,totals=totals,initial_wait_after_filter=grouped)
    return out
