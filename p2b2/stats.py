"""Compare real runs, separating the effects of scheduling and phase protection."""
from p2b2.core import MARKS,GRID,LIMIT
from p2.stats import estimate,metrics,at,integrate
from statistics import mean
from collections import Counter

def validate_trace(a,x):
    assert len(x['integer'])==len(x['events']) and all(type(b)==bool for b in x['integer'])
    ds=x['decisions']
    assert len(ds)<=len(MARKS[a])
    assert all(0<=i<len(ds) and ds[i][3] and t>=MARKS[a][i] for t,_,i in x['events'] if i>=0)
    prev=0
    for n,phase,old,take in ds:
        assert 0<=prev<=n<=x['natural'] and phase in ('inside','closed','unknown')
        assert take==(phase=='inside' or a in ('grid','progress') or (a=='fallback' and not old))
        prev=n
    if len(ds)<len(MARKS[a]):assert any(i<0 for t,h,i in x['events'])

def phase_stats(rows,a):
    stat={phase:Counter(n=0,taken=0,without_prior=0,up=0,down=0,published=0) for phase in ('inside','closed','unknown')}
    for r in rows:
        x=r['arms'][a]
        ds=x['decisions']
        for n,phase,old,take in ds:
            c=stat[phase];c['n']+=1;c['taken']+=int(take);c['without_prior']+=int(not old)
        old=0
        for t,h,i in x['events']:
            if i>=0:
                c=stat[ds[i][1]];c['published']+=1
                c['up']+=int(h>old);c['down']+=int(h<old)
            old=h
    return {k:dict(c) for k,c in stat.items()}

def confirm(rows):
    arms=list(rows[0]['arms'])
    stats={a:metrics(rows,a) for a in arms}
    for a,v in stats.items():
        v['phases']=phase_stats(rows,a)
        v['shots']=sum(z['taken'] for z in v['phases'].values())
        v['skipped']=sum(z['n'] for z in v['phases'].values())-v['shots']
        v['branch_charge']=v['tokens']-v['natural']
    pairs=[('guard7','grid'),('guard4','progress'),('guard7','progress'),('grid','progress'),('guard7','guard4')]
    if 'fallback' in stats:pairs.append(('fallback','guard7'))
    comparisons={}
    for a,b in pairs:
        v=estimate(rows,a,b)
        v['token_pct']=100*(stats[a]['tokens']/stats[b]['tokens']-1)
        v['shot_pct']=100*(stats[a]['shots']/stats[b]['shots']-1)
        comparisons[a+'-'+b]=v
    # Keep natural events unchanged, remove only snapshots taken outside thought.
    replay=[]
    for r in rows:
        arms={}
        for a in ('grid','progress','guard7','guard4'):
            z=r['arms'][a]
            arms[a]=z
            arms[a+'_integer']=dict(z,events=[e for e,ok in zip(z['events'],z['integer'],strict=True) if e[2]<0 or ok])
            if a in ('grid','progress'):
                arms[a+'_drop']=dict(z,events=[e for e in z['events'] if e[2]<0 or z['decisions'][e[2]][1]=='inside'])
        replay.append(dict(r,arms=arms))
    comparisons_replay=[('guard7_integer','grid_integer'),('guard4_integer','progress_integer'),
                       ('guard7','grid_integer'),('grid_drop','grid'),('progress_drop','progress'),
                       ('grid_integer','grid'),('guard7_integer','guard7')]
    playback=dict(metrics={a:metrics(replay,a) for a in replay[0]['arms'] if '_' in a},
                  contrasts={a+'-'+b:estimate(replay,a,b) for a,b in comparisons_replay})
    return dict(replay=playback,metrics=stats,contrasts=comparisons,
        passed=comparisons['guard7-grid']['ci975'][0]>0,
        sources={s:estimate([r for r in rows if r['source']==s],'guard7','grid')
                 for s in sorted({r['source'] for r in rows})})
