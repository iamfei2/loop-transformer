"""P0-D deadline outcomes, paired comparisons and resource accounting from real requests."""
from collections import Counter,defaultdict
from statistics import mean,median
import datetime,itertools,math,sys
import numpy as np
from p0d.common import *
from p0d.verify import decode,cue,special
from followup.verify import scalar

def split_counts(panel):
    return dict(n=len(panel),correct=sum(x['hit'] for x in panel),
                parsed=sum(x['pred'] is not None for x in panel),
                strict=sum(x['strict'] for x in panel),literal=sum(x['literal'] for x in panel))

def byitem(trial,k,initial,y):
    parts=trial['parts']
    v=parts['natural']['rows'][k]
    short=parts.get('short',{}).get('rows',{}).get(k)
    pub=trial['published'][k]
    br=pub['branch'];pred=pub['pred']
    m=trial['cell'].split('-')[1]
    ids=v['tokens']
    full=initial+ids
    nat=grade(decode(full))
    candidate=None;origin='none';finish=None
    if short:
        tail=ids if m=='tail' else []
        if tail and tail[-1] in special:tail=tail[:-1]
        text=decode(initial+tail+cue+short['tokens'])
        candidate=grade(text)
    if br=='short':
        origin=text;finish=short['finish']
    if br=='natural':
        origin=decode(full);finish=v['finish']
    hit=pred==y
    used=len(ids)+(len(cue)+len(short['tokens']) if short else 0)
    return dict(pred=pred,hit=int(hit),strict=int(hit and finish=='stop'),literal=int(scalar(origin)==y),
                selected=br,reason=finish,used=used,natural=nat,natural_n=len(ids),
                candidate=candidate,issued=short is not None)

def timing(trial):
    info={}
    for key,part in trial['parts'].items():
        vals=list(part['rows'].values())
        tt=[x['first']-x['admit'] for x in vals if x['first'] is not None]
        info[key]=dict(n=len(vals),prompt=sum(v['prompt'] for v in vals),cached=sum((v['cached'] or 0) for v in vals),
               hit_requests=sum((v['cached'] or 0)>0 for v in vals),generated=sum(len(v['tokens']) for v in vals),
               cancelled=sum(v['finish']=='cancel' for v in vals),
               cancelled_tokens=sum(len(v['tokens']) for v in vals if v['finish']=='cancel'),
               stop=sum(v['finish']=='stop' for v in vals),length=sum(v['finish']=='length' for v in vals),
               first=tt,wall=part['end']-part['begin'],cancel_s=part['end']-part['cancel_start'])
    return dict(parts=info,elapsed=trial['seconds'],prewarm=trial['prewarm'],peak=trial['peak'],
                at=trial['t'],published_at=[t for t in [trial['natural_published'],trial['early_published'],trial['seconds']] if t is not None])

def pair(rows,a,b,field='hit',full=False):
    keys=[k for k,x in rows.items() if x['eligible'] or full]
    vals=[rows[k] for k in keys]
    diff=np.array([v[a][field]-v[b][field] if v['eligible'] else 0 for v in vals])
    w=int(sum(diff==1));l=int(sum(diff==-1))
    p=min(1.,math.ldexp(float(sum(math.comb(w+l,i) for i in range(min(w,l)+1))),1-w-l))
    die=[int(sum(z for v,z in zip(vals,diff) if v['die']==d)) for d in DIES]
    perm=[abs(sum(x*y for x,y in zip(signs,die))) for signs in itertools.product((-1,1),repeat=8)]
    rng=np.random.default_rng(261227)
    means=np.concatenate([rng.choice(diff,(500,len(diff))).mean(axis=1)*100 for _ in range(20)])
    return dict(n=len(diff),wins=w,ties=len(diff)-w-l,losses=l,net=w-l,
                delta_pp=100*(w-l)/len(diff),ci_pp=np.percentile(means,[2.5,97.5]).tolist(),p=p,
                die=die,signflip=sum(x>=abs(w-l) for x in perm)/256,
                win_ids=[k for k,x in zip(keys,diff) if x==1],loss_ids=[k for k,x in zip(keys,diff) if x==-1])

def resource_summary(timings):
    s=dict(max_s=max(z['elapsed'] for z in timings),mean_s=mean(z['elapsed'] for z in timings),
           warm_mean=mean(z['prewarm'] for z in timings),
           over=sum(z['elapsed']>CLOCK for z in timings))
    for key in ('natural','short'):
        vals=[z['parts'][key] for z in timings if key in z['parts']]
        if not vals:continue
        row={field:sum(v[field] for v in vals) for field in ('n','prompt','cached','hit_requests',
             'generated','cancelled','cancelled_tokens','stop','length','cancel_s')}
        tt=[t for v in vals for t in v['first']]
        row['first_med_s']=median(tt) if tt else None
        row['first_p90_s']=float(np.percentile(tt,90)) if tt else None
        row['ratio']=row['cached']/row['prompt'] if row['prompt'] else None
        s[key]=row
    s['charged']=s['natural']['generated']+s.get('short',{}).get('generated',0)+22*s.get('short',{}).get('n',0)
    return s

def build(folder=R,cells=CELLS):
    R=folder
    gold=get(R/'answers.json')
    questions=get(R/'questions.json')
    rows={r['id']:dict(y=gold[r['id']],domain=r['domain'],source=r['source']) for r in questions}
    logs=defaultdict(dict);natural=defaultdict(dict)
    for d in DIES:
        path=R/str(d)
        initial=get(path/'initial.json')
        logs[str(d)]['initial']={k:initial[k] for k in ('seconds','peak')}
        for k,v in initial['rows'].items():
            hit=v['parsed']==gold[k]
            rows[k].update(die=d,initial=dict(pred=v['parsed'],hit=int(hit),strict=int(hit and v['finish']=='stop'),
                 literal=int(scalar(v['text'])==gold[k]),used=len(v['tokens']),reason=v['finish']),
                 eligible=v['finish']=='length' and v['parsed'] is None)
        for c in cells:
            data=get(path/(c+'.json'))
            logs[str(d)][c]=timing(data)
            for k in data['published']:
                rows[k][c]=byitem(data,k,initial['rows'][k]['tokens'],gold[k])
                natural[c][k]=data['parts']['natural']['rows'][k]['tokens']
    init=[x['initial'] for x in rows.values()]
    active={k:x for k,x in rows.items() if x['eligible']}
    summary=dict(initial=split_counts(init),eligible=len(active),cells={},comparisons={},source={})
    summary['initial']['used']=sum(x['used'] for x in init)
    summary['initial']['cut']=sum(x['reason']=='length' for x in init)
    for c in cells:
        sub=[x[c] for x in active.values()]
        allrows=[x.get(c,x['initial']) for x in rows.values()]
        wall=resource_summary([logs[str(d)][c] for d in DIES])
        assert wall['charged']==sum(x['used'] for x in sub)
        summary['cells'][c]=dict(triggered=split_counts(sub),overall=split_counts(allrows),timing=wall,
             branches=dict(Counter(x['selected'] for x in sub)),
             by_branch={b:sum(x['hit'] for x in sub if x['selected']==b) for b in ('short','natural')},
             candidate_hits=sum(x[c]['candidate']==x['y'] for x in active.values()))
    for temp in ('hot','cold'):
        for name in ('rewind','tail','early'):
            a,b=temp+'-'+name,temp+'-direct'
            if a in cells and b in cells:summary['comparisons'][a+'_vs_'+b]=pair(rows,a,b)
        for name in ('tail','early'):
            a,b=temp+'-'+name,temp+'-rewind'
            if a in cells and b in cells:summary['comparisons'][a+'_vs_'+b]=pair(rows,a,b)
    for arm in POLICIES:
        a,b='hot-'+arm,'cold-'+arm
        if a in cells and b in cells:summary['comparisons'][a+'_vs_'+b]=pair(rows,a,b)
    for key,test in summary['comparisons'].items():
        a,b=key.split('_vs_')
        matches=[]
        for k in active:
            i,j=natural[a][k],natural[b][k]
            lim=min(len(i),len(j))
            if lim and i[:lim]==j[:lim]:matches.append(k)
        test['matched_prefix']=len(matches)
        test['matched_wins']=len(set(matches)&set(test['win_ids']))
        test['matched_losses']=len(set(matches)&set(test['loss_ids']))
    a,b='hot-rewind','hot-direct'
    prim=summary['comparisons'][a+'_vs_'+b]
    summary['primary']=dict(eligible=prim,full=pair(rows,a,b,full=True),strict=pair(rows,a,b,'strict'),
           literal=pair(rows,a,b,'literal'),passed=prim['net']>0 and prim['p']<.05,
           recovered_absent=sum(active[k][b]['pred'] is None for k in prim['win_ids']),
           gained_via_short=sum(active[k][a]['selected']=='short' for k in prim['win_ids']))
    for ns in ('source','domain'):
        panel={}
        for z in sorted(set(v[ns] for v in rows.values())):
            valid=[v for v in rows.values() if v[ns]==z]
            r=[v for v in valid if v['eligible']]
            panel[z]=dict(total=len(valid),initial=sum(v['initial']['hit'] for v in valid),
                          triggered=len(r),correct={c:sum(v[c]['hit'] for v in r) for c in cells})
        summary[ns]=panel
    return rows,dict(logs),summary

def devices(folder=R):
    R=folder
    sam=[json.loads(v) for v in (R/'devices.jsonl').read_text().splitlines() if v.strip()]
    out={}
    for d in DIES:
        start=(R/f'die{d}.log').read_text().split(' load {')[0].splitlines()[-1]
        z=[s['dies'][str(d)] for s in sam if s['dies'].get(str(d),{}).get('phase') in ('initial',*CELLS)]
        groups=defaultdict(list)
        for x in z:groups[x['phase']].append(x['core'])
        out[str(d)]=dict(start=datetime.datetime.fromisoformat(start).replace(tzinfo=datetime.timezone.utc).timestamp(),
          end=get(R/str(d)/'status.json')['t'],samples=len(z),mean_core=mean(v['core'] for v in z),
          by_phase={k:[len(a),mean(a)] for k,a in groups.items()},
          peak_temp=max(v['temp'] for v in z),peak_mib=max(v['hbm'] for v in z))
    return dict(dies=out,seconds=max(x['end'] for x in out.values())-min(x['start'] for x in out.values()),
                die_hours=sum(x['end']-x['start'] for x in out.values())/3600,
                core_mean=sum(x['mean_core']*x['samples'] for x in out.values())/sum(x['samples'] for x in out.values()),
                peak_mib=max(x['peak_mib'] for x in out.values()),peak_temp=max(x['peak_temp'] for x in out.values()))

def check_statistics(rows,stats,folder=R,cells=CELLS):
    R=folder
    # Independent count from the engine's published answers, plus a second test calculation.
    labels=get(R/'answers.json')
    published=defaultdict(dict)
    for cell in cells:
        charge=0;hits=0
        for d in DIES:
            raw=get(R/str(d)/(cell+'.json'))
            for k,v in raw['published'].items():
                assert k not in published[cell] and v['pred']==rows[k][cell]['pred']
                published[cell][k]=int(v['pred']==labels[k])
                hits+=published[cell][k]
                assert rows[k][cell]['hit']==published[cell][k]
            for name,part in raw['parts'].items():
                charge+=sum(len(v['tokens'])+22*(name=='short') for v in part['rows'].values())
        assert stats['cells'][cell]['timing']['charged']==charge
        assert hits==stats['cells'][cell]['triggered']['correct']
        assert hits+stats['initial']['correct']==stats['cells'][cell]['overall']['correct']
    for k,v in stats['comparisons'].items():
        a,b=k.split('_vs_')
        assert set(published[a])==set(published[b])
        delta=[published[a][i]-published[b][i] for i in rows if i in published[a]]
        w,l=delta.count(1),delta.count(-1)
        assert (w,l,len(delta)-w-l)==(v['wins'],v['losses'],v['ties'])
        exact=min(1,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
        assert abs(v['p']-exact)<1e-10
        if k=='hot-rewind_vs_hot-direct':
            idx=np.random.default_rng(261227).integers(len(delta),size=(10000,len(delta)))
            ci=np.quantile(np.asarray(delta)[idx].mean(axis=1)*100,[.025,.975])
            assert np.allclose(ci,v['ci_pp'])
    print('PASS published integer outcomes, incurred costs, paired counts, exact p and primary interval')
def audit(write=False,folder=R,cells=CELLS):
    R=folder
    rows,logs,stats=build(folder,cells)
    check_statistics(rows,stats,folder,cells)
    hw=devices(folder)
    for name,value in [('scored',rows),('timings',logs),('summary',stats),('hardware',hw)]:
        file=R/(name+'.json')
        if write and not file.exists():save(file,value)
        assert get(file)==value,name
    print('PASS outcomes, timing and hardware summaries')
    print('initial',stats['initial'],'trigger',stats['eligible'])
    print('primary',{k:v for k,v in stats['primary']['eligible'].items() if not k.endswith('_ids')})
    for key,v in stats['cells'].items():
        print(key,v['triggered'],v['timing']['charged'],v['timing']['over'])
if __name__=='__main__':audit('--write' in sys.argv)
