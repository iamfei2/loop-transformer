"""Answer-free, paired estimates from the release. No private prompts or learned models."""
from collections import Counter,defaultdict
from statistics import mean
from scipy.stats import binomtest
from math import isfinite,log
import numpy as np
from p2b4.core import ARMS,GRID,LIMIT,MAX_TOKENS
from p2b4.effects import area,contrasts,decomposition
from p2b4.review import Replay,channels,replayable
from p2b4.ranker import JOINT,WITH_PROBS

def trace(a,x):
    """Verify every change of mind, including restorations of formerly rejected proposals."""
    ds=x['marks'];events=x['events']
    assert 0<=x['main']<=x['tokens']<=MAX_TOKENS and len(ds)<=7
    prev=0;seen=set();values={}
    with_p=a in WITH_PROBS
    obs=Replay(with_p)
    curves={k:[] for k in replayable(a)}
    primary={'joint':'rank','repeat':'grid','guard7':'grid','fallback':'grid'}.get(a,a)
    assert primary in curves
    for j,e in enumerate(events):
        t,i,y,v=e['t'],e['i'],e['y'],e['v']
        assert prev<=t<=LIMIT and 0<=e['ms']<=1000*t and type(i)==int
        prev=t
        assert y in (0,1) and e['alt'] in (0,1)
        if v>=0:assert values.setdefault(v,y)==y
        else:assert y==0
        if i>=0:
            assert 0<=i<len(ds) and i not in seen and ds[i][-1] and ds[i][0]<=t
            assert e['in']==(ds[i][2]=='inside')
            seen.add(i)
        else:assert i==-1 and not e['in']
        if i>=0 and with_p:
            assert isfinite(e['p']) and e['p']<=.01 and 0<=e['h']<=log(8)+1.e-6
        else:assert e['p'] is None and e['h'] is None
        refs=obs.append(e)
        assert e['d']==[refs.get(k,refs['grid']) for k in channels(a)]
        for k,idx in refs.items():
            if idx>=0:
                assert idx<=j and (i==-1 or k=='raw' or events[idx]['v']>=0)
                curves[k].append((t,events[idx]['y'],events[idx]['alt'],i,idx,j))
    assert sum(values.values())<=1
    last=0
    for i,(t,n,phase,prior,take) in enumerate(ds):
        assert last<=n<=x['main'] and GRID[i]<=t<=LIMIT
        assert i==0 or t>=ds[i-1][0]
        assert phase in ('inside','closed','unknown')
        assert not any(e['i']==-1 and e['t']<=t for e in events)
        assert prior==any(e[0]<=t for e in curves[primary])
        assert take==(a not in ('guard7','fallback') or phase=='inside' or (a=='fallback' and not prior))
        last=n
    assert len(ds)==len(GRID) or any(e['i']==-1 for e in events)
    # An oracle can retain a correct scalar snapshot if observed, but has no veto on a natural answer.
    curves['oracle']=[(e['t'],e['y'],e['alt'],e['i'],j,j) for j,e in enumerate(events) if e['i']==-1 or e['y']==1]
    return curves,primary

def terminal(curve,t=LIMIT):
    return next((v[1] for v in reversed(curve) if v[0]<=t),None)

def metric(curve):
    return dict(auc=area(curve),literal=area([(t,y2) for t,_,y2,*_ in curve]),
                coverage=(LIMIT-curve[0][0])/LIMIT if curve else 0.,
                final=int(terminal(curve)==1),delivered=int(bool(curve)),
                **{f't{t}':int(terminal(curve,t)==1) for t in GRID})

def update_counts(events,curve):
    chosen={p[-1]:p[-2] for p in curve}
    old=None;counts=Counter()
    for j,e in enumerate(events):
        if e['i']==-1:continue
        counts['proposed']+=1
        if e['v']<0:
            counts['invalid']+=1
            if j in chosen:old=j
            continue
        idx=chosen.get(j,old)
        assert idx is not None
        a=int(old is not None and events[old]['y']==1);b=events[idx]['y']
        phase='inside' if e['in'] else 'outside'
        counts[phase+'_valid']+=1
        if old is None and b:counts[phase+'_first_correct']+=1
        if a==0 and b==1:
            counts['up']+=1;counts[phase+'_up']+=1
        if a==1 and b==0:
            counts['down']+=1;counts[phase+'_down']+=1
        if b>e['y']:counts['saved_vs_current']+=1
        if b<e['y']:counts['missed_vs_current']+=1
        if j in chosen and idx!=j:
            counts['restored']+=1
            if b>a:counts['restored_correct']+=1
            if b<a:counts['restored_damage']+=1
        if j not in chosen:counts['hold']+=1
        old=idx
    return counts

def details(r,transitions):
    m={};cost={};ys={}
    for a in ARMS:
        x=r['arms'][a]
        curves,live=trace(a,x)
        m[a]=metric(curves[live])
        ys[a]={k:area(v) for k,v in curves.items()}
        transitions[a].update(update_counts(x['events'],curves[live]))
        if a=='joint':
            for name,curve in curves.items():
                m['same_'+name]=metric(curve)
                if name!='oracle':transitions['same_'+name].update(update_counts(x['events'],curve))
        cost[a]=dict(tokens=x['tokens'],main=x['main'],shots=sum(int(q[-1]) for q in x['marks']))
    assert all(m['same_'+a]['coverage']==m['same_grid']['coverage'] for a in JOINT)
    assert m['joint']==m['same_rank']
    assert m['same_oracle']['auc']+1e-12>=max(m['same_'+a]['auc'] for a in JOINT)
    values={}
    for a in ('rank','lite','select','repeat','guard7','fallback','joint'):
        values[a+'-grid']=m[a]['auc']-m['grid']['auc']
    for a in ('select','lite','guard7','fallback','repeat'):
        values['rank-'+a]=m['rank']['auc']-m[a]['auc']
    values['rank-grid_mean']=m['rank']['auc']-(m['grid']['auc']+m['repeat']['auc'])/2
    for a in ('select','lite'):
        vals=decomposition(ys[a][a],ys[a]['grid'],ys['grid'][a],ys['grid']['grid'])
        for k,v in vals.items():
            if k!='live':values[a+'_'+k]=v
    for a in ('grid','select','lite','vote','confidence','phase','pair','raw'):
        values['joint_rank-'+a]=ys['joint']['rank']-ys['joint'][a]
    for a in ('select','lite','pair','vote','confidence','phase','oracle','raw'):
        values['joint_'+a+'-grid']=ys['joint'][a]-ys['joint']['grid']
    # Rank requires probabilities absent on vanilla Grid. Only this one-sided identity is observed.
    values['rank_policy_on_rank']=ys['rank']['rank']-ys['rank']['grid']
    values['rank_stream_at_grid']=ys['rank']['grid']-ys['grid']['grid']
    assert abs(values['rank-grid']-values['rank_policy_on_rank']-values['rank_stream_at_grid'])<1.e-12
    for a,b in [('rank','grid'),('rank','select'),('same_rank','same_select'),('same_rank','same_grid')]:
        for stat in ('literal','coverage'):
            values[stat+'_'+a+'-'+b]=m[a][stat]-m[b][stat]
    return {k:r[k] for k in ('id','seed','cohort','kind','source')}|dict(metrics=m,cost=cost,values=values)

def pair_end(qs,a,b):
    out=[]
    for w in range(3):
        diffs=[r['metrics'][a]['final']-r['metrics'][b]['final'] for r in qs if r['seed']==w]
        win,loss=diffs.count(1),diffs.count(-1)
        out.append(dict(win=win,loss=loss,tie=len(diffs)-win-loss,
                   exact_p=float(binomtest(win,win+loss).pvalue) if win+loss else 1.))
    return out

def subgroup(qs):
    means={}
    for a,m in qs[0]['metrics'].items():
        means[a]={k:mean(r['metrics'][a][k] for r in qs) if k in ('auc','literal','coverage')
                  else sum(r['metrics'][a][k] for r in qs) for k in m}
        if a in ARMS:means[a].update({k:sum(r['cost'][a][k] for r in qs) for k in qs[0]['cost'][a]})
    matched={}
    for k in ('rank-grid','select-grid','repeat-grid','joint_rank-select','joint_rank-grid','joint_rank-pair'):
        byid=defaultdict(list)
        for r in qs:byid[r['id']].append(r['values'][k])
        diffs=sorted(mean(xs) for xs in byid.values())
        trimmed=max(1,len(diffs)//100)
        matched[k]=dict(positive=sum(d>1e-12 for d in diffs),negative=sum(d<-1e-12 for d in diffs),
                        trim_1pct_pp=100*mean(diffs[trimmed:-trimmed]) if len(diffs)>2 else 0.)
    return dict(runs=len(qs),metrics=means,effects=contrasts(qs),direction=matched,
                terminal={a+'-'+b:pair_end(qs,a,b) for a,b in [('rank','grid'),('rank','select'),
                 ('same_rank','same_select'),('same_rank','same_grid'),('select','grid'),('repeat','grid')]})

def summarize(rows):
    transitions=defaultdict(Counter)
    qs=[details(r,transitions) for r in rows]
    splits={'all':qs}
    for field in ('kind','source'):
        for tag in sorted({r[field] for r in qs}):
            splits[tag]=[r for r in qs if r[field]==tag]
    drift={};decisions={}
    for a in rows[0]['drift']:
        agg=Counter()
        for r in rows:
            v=r['drift'][a];agg.update(v)
            assert 0<=v['shared']<=v['shorter'] and 0<=v['same']<=v['matched']<=7
        drift[a]=dict(agg)
    for a in ARMS:
        samples=[e['ms'] for r in rows for e in r['arms'][a]['events'] if e['i']>=0]
        decisions[a]=dict(n=len(samples),mean_ms=mean(samples) if samples else 0.,
                          p95_ms=float(np.percentile(samples,95)) if samples else 0.)
    summary={tag:subgroup(group) for tag,group in splits.items()}
    gates={}
    for tag,keys in [('all',('rank-grid','joint_rank-select')),('frac',('rank-grid','joint_rank-grid'))]:
        if tag in summary:
            gates[tag]={k:all(summary[tag]['effects'][k][u]['ci9875'][0]>0 for u in ('by_question','by_batch'))
                        for k in keys}
    return dict(panels=summary,decisions=decisions,transitions={k:dict(v) for k,v in transitions.items()},
                gates=gates,drift=drift),qs

def differences(panels):
    q,r=panels['e2e'],panels['r1']
    both=[]
    for x,z in zip(q,r,strict=True):
        assert all(x[k]==z[k] for k in ('id','seed','cohort','kind','source'))
        both.append(dict(id=x['id'],seed=x['seed'],cohort=x['cohort'],values={
          k:x['values'][k]-z['values'][k] for k in ('rank-grid','joint_rank-select','joint_rank-grid',
           'select-grid','select_policy','select_stream','repeat-grid')}))
    return contrasts(both)
