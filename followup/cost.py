"""Paired cost estimates, cluster holdouts and counterfactual ranking checks."""
import itertools
from collections import defaultdict,Counter
from statistics import mean,median
from followup.design import *
from report import measure,root

def original():
    x=measure()
    assert x==load(root/'costs.json') and x['complete'] and x['same_injection_state']==320
    out=[]
    for key,vs in x['rows'].items():
        b,k,w=map(int,key.split('_'))
        for v in vs:
            out.append(dict(d=v['die'],b=b,k=k,w=w,g=w,r=0,
                own=1000*v['own_s'],spill=1000*v['bg_tail_delta_s']))
    return out

def read_new(partial=False):
    out=[];ctrl=[]
    for d in DIES:
        schedule=design(d)
        for j in range(0,len(schedule),6):
            paths=[ROOT/str(d)/f'c{i:03}.json' for i in range(j,j+6)]
            if partial and not all(p.is_file() for p in paths):continue
            rows=list(map(load,paths))
            for x,a in zip(rows,schedule[j:j+6]):
                assert x['die']==d and all(x[k]==v for k,v in a.items())
                assert len(x['before'])==len(x['bg_end'])==x['b']
                assert x['before']==rows[0]['before'] and min(x['before'])==8
                assert len(x['inj_end'])==len(x['cached'])==len(x['ttft'])==(1 if x['group'] else x['k'])
                assert all(0<z<=x['seconds']<=x['total'] for z in x['inj_end']+x['bg_end'])
                assert all(0<a<=b for a,b in zip(x['ttft'],x['inj_end']))
                if x['length']==64:assert not any(x['cached'])
                if x['warm']:assert set(x['cached'])=={128}
            a,b=[max(rows[i]['bg_end'])*1000 for i in (0,5)]
            ctrl.append(dict(d=d,b=rows[0]['b'],length=rows[0]['length'],r=rows[0]['rep'],diff=b-a))
            for x in rows[1:-1]:
                out.append(dict(d=d,b=x['b'],k=x['k'],w=int(x['warm']),g=int(x['group']),
                    r=x['rep'],length=x['length'],cache=x['cached'],own=max(x['inj_end'])*1000,
                    ttft=min(x['ttft'])*1000,spill=max(x['bg_end'])*1000-(a+b)/2))
    return out,ctrl

def group(rows,names):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[n] for n in names)].append(row)
    return groups

def predict(train,test,field,model):
    dims={'constant':'','action':'k','load':'b','joint':'bk','joint_prefix':'bkw','action_prefix':'kw'}
    if model=='additive':
        preds=[predict(train,test,field,m) for m in ('load','action','constant')]
        return [a+b-c for a,b,c in zip(*preds)]
    names=dims[model]
    table={key:median(x[field] for x in values) for key,values in group(train,names).items()}
    return [table[tuple(x[n] for n in names)] for x in test]

def score(train,test,field,model):
    z=[dict(x,p=p) for x,p in zip(test,predict(train,test,field,model))]
    errs=[abs(x['p']-x[field]) for x in z]
    hits=[]
    for rows in group(z,'dbwr').values():
        for a,b in itertools.combinations(rows,2):
            value=(a['p']-b['p'])*(a[field]-b[field])
            hits.append(1. if value>0 else 0. if value<0 else .5)
    return mean(errs),mean(hits)

def cv(rows,board=True,external=None):
    result={}
    unit=lambda x:x['d']//(2 if board else 1)
    for f in ('spill','own'):
        result[f]={}
        methods=['constant','action','load','additive','joint']
        if any(x['w'] for x in rows):methods+=['action_prefix','joint_prefix']
        for m in methods:
            pairs=[]
            for u in sorted(set(map(unit,rows))):
                train=[x for x in (external or rows) if unit(x)!=u]
                test=[x for x in rows if unit(x)==u]
                pairs.append(score(train,test,f,m))
            errors,acc=zip(*pairs)
            result[f][m]=dict(mae_ms=mean(errors),by_holdout_ms=errors,rank=mean(acc))
    return result

def gate(scores):
    models=scores['spill']
    best=min(('action','load'),key=lambda m:models[m]['mae_ms'])
    base,joint=models[best],models['joint']
    pct=100*(1-joint['mae_ms']/base['mae_ms'])
    wins=sum(a<b for a,b in zip(joint['by_holdout_ms'],base['by_holdout_ms']))
    return dict(stronger=best,mae_reduction_pct=pct,wins=wins,passes=pct>=10 and wins>=3)

def describe(rows):
    return {str(b):{'n':len(xs),'negative':sum(a['spill']<0 for a in xs),
             'median_spill_ms':median(a['spill'] for a in xs),'median_own_ms':median(a['own'] for a in xs),
             'spill_by_k':{str(k):median(v['spill'] for v in vals) for (k,),vals in group(xs,'k').items()}}
             for (b,),xs in sorted(group(rows,'b').items())}

def cache_effect(xs):
    effects=defaultdict(list)
    for rows in group(xs,'db').values():
        grid={(x['w'],x['g']):x for x in rows}
        assert len(grid)==4
        for f in ('ttft','own','spill'):
            for i in (0,1):
                effects[f+'_warm_minus_cold_group'+str(i)].append(grid[1,i][f]-grid[0,i][f])
                effects[f+'_group_minus_single_warm'+str(i)].append(grid[i,1][f]-grid[i,0][f])
    return {k:dict(n=len(v),median_ms=median(v),mean_ms=mean(v),negative=sum(x<0 for x in v)) for k,v in effects.items()}

def analyze():
    old=original()
    new,controls=read_new()
    short=[x for x in new if x['length']==64]
    long=[x for x in new if x['length']==256]
    assert (len(short),len(long),len(controls))==(320,96,104)
    scores=cv(short)
    return dict(old=describe(old),old_leave_die=cv(old,False),old_leave_board=cv(old),short=describe(short),
                short_leave_board=scores,short_leave_die=cv(short,False),old_to_short=cv(short,external=[x for x in old if x['w']==0]),
                decision=gate(scores),median_abs_control_drift_ms=median(abs(x['diff']) for x in controls if x['length']==64),
                cache_effect=cache_effect(long),cold_hits=sum(any(x['cache']) for x in long if not x['w']),
                warm_hits=sum(any(x['cache']) for x in long if x['w']))
if __name__=='__main__':
    result=analyze()
    dump(ROOT/'cost-summary.json',result)
    print(result['decision'])
