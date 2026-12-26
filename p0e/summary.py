"""Rebuild all tables from independently verified timed request archives."""
import math,sys
from statistics import mean,median
from collections import Counter
from p0e.core import *
from p0e.resources import resources
from p0e.diagnostics import build as diagnose
from p0e.flows import study
from p0e.sensitivity import study as sensitivity
from p0e.verify import repeated,verify
from p0d.report import pair
from p0d.verify import decode,integer,cue,special

def measure(z):
    nat=z['parts'].get('natural',{})
    sh=z['parts'].get('short',{})
    n=list(nat.get('rows',{}).values());s=list(sh.get('rows',{}).values())
    outcome=Counter(v['finish'] for v in n)
    return dict(seconds=z['seconds'],prewarm=z['prewarm'],route=z['route_s'],over=int(z['seconds']>z['limit']),
        skipped=len(z['skipped']),natural=len(n),ended=outcome['stop'],cancelled=outcome['cancel'],
        loop_abort=outcome['repeat'],refill=sum(v['enter']>0 for v in n),
        natural_tokens=sum(len(v['tokens']) for v in n),
        cancelled_tokens=sum(len(v['tokens']) for v in n if v['finish']=='cancel'),
        loop_abort_tokens=sum(len(v['tokens']) for v in n if v['finish']=='repeat'),
        short=len(s),first_close=sum(v['finish']=='closed' for v in s),
        short_limit=sum(len(v['tokens'])==16 for v in s),short_tokens=sum(len(v['tokens']) for v in s),
        prompt=sum(v['prompt'] for v in n+s),cached=sum(v['cached'] or 0 for v in n+s),
        charged=sum(len(v['tokens']) for v in n+s)+22*len(s),
        depth=mean(nat['busy']) if nat.get('busy') else 0.,
        short_s=z['seconds']-z['natural_at'] if sh else 0.,
        natural_ttft=[v['first']-v['admit'] for v in n if v['first'] is not None],
        short_ttft=[v['first']-v['admit'] for v in s if v['first'] is not None])
def aggregate(data):
    out={}
    for field in data[0]:
        if field.endswith('_ttft'):
            all_times=[x for v in data for x in v[field]]
            out[field+'_median']=median(all_times) if all_times else None
        elif field in ['seconds','route','prewarm','depth','short_s']:
            out[field+'_mean']=mean(v[field] for v in data)
            out[field+'_max']=max(v[field] for v in data)
        else:out[field]=sum(v[field] for v in data)
    out['cache_fraction']=out['cached']/out['prompt']
    return out

def base():
    g=get(E/'answers.json')
    qs=get(E/'questions.json')
    data={}
    for d in DIES:
        for i in (0,1):
            data.update(get(E/str(d)/f'initial{i}.json')['rows'])
    table={}
    for j,x in enumerate(qs):
        k=x['id'];r=data[k]
        el=r['finish']=='length' and r['parsed'] is None
        table[k]=dict(y=g[k],die=8+j%8,source=x['source'],domain=x['domain'],eligible=el,
            repeat=repeated(r['tokens']) if el else None,
            initial=dict(pred=r['parsed'],hit=int(r['parsed']==g[k]),finish=r['finish'],used=len(r['tokens'])))
    return table

def cell(panel,c):
    timings={};seen=set()
    for d in DIES:
        z=get(E/str(d)/(c+'.json'))
        timings[str(d)]=measure(z)
        a=z['parts'].get('natural',{}).get('rows',{})
        b=z['parts'].get('short',{}).get('rows',{})
        for k,v in z['published'].items():
            assert k not in seen and panel[k]['eligible'] and panel[k]['die']==d
            seen.add(k)
            n=a.get(k);s=b.get(k);h=panel[k];target=h['y']
            hit=int(v['pred']==target)
            finish=(s if v['branch']=='short' else n)['finish'] if v['branch']!='none' else 'none'
            strict=int(hit and finish in ('closed','stop'))
            h[c]=dict(pred=v['pred'],hit=hit,strict=strict,branch=v['branch'],finish=finish,
                skipped=k in z['skipped'],admitted=n is not None,refill=n is not None and n['enter']>0,
                end_nat=n['finish'] if n else None,issued=s is not None,
                used=(len(n['tokens']) if n else 0)+(22+len(s['tokens']) if s else 0))
    assert seen=={k for k,x in panel.items() if x['eligible']}
    g=[panel[k][c] for k in seen];hw=aggregate(list(timings.values()))
    assert hw['charged']==sum(x['used'] for x in g)
    hits=sum(v['hit'] for v in g)
    first=sum(h['initial']['hit'] for h in panel.values())
    assert all(v['used']<=2048 for v in g)
    return dict(correct=hits,overall=first+hits,n=len(g),parsed=sum(v['pred'] is not None for v in g),
       strict=sum(v['strict'] for v in g),by_branch={b:sum(v['hit'] for v in g if v['branch']==b)
           for b in ('short','natural')},cost=hw,by_die=timings)

def compare(rows,a,b):
    p=pair(rows,a,b)
    # Additional binomial test evaluated from the published labels.
    w=sum(v[a]['pred']==v['y']!=v[b]['pred'] for v in rows.values() if v['eligible'])
    l=sum(v[b]['pred']==v['y']!=v[a]['pred'] for v in rows.values() if v['eligible'])
    assert w==p['wins'] and l==p['losses']
    assert abs(p['p']-min(1.,sum(math.comb(w+l,j) for j in range(min(w,l)+1))*2/2**(w+l)))<1e-12
    return p
def holm(table):
    prev=0
    for j,(k,item) in enumerate(sorted(table.items(),key=lambda a:a[1]['p'])):
        item['holm']=prev=min(1,max(prev,item['p']*(len(table)-j)))
def stratum(rows):
    return dict(n=len(rows),correct={c:sum(x[c]['hit'] for x in rows) for c in CELLS},
       charges={c:sum(x[c]['used'] for x in rows) for c in CELLS},
       admitted={c:sum(x[c]['admitted'] for x in rows) for c in CELLS})
def build():
    rows=base()
    agg={c:cell(rows,c) for c in CELLS}
    initial=[v['initial'] for v in rows.values()]
    first=dict(correct=sum(x['hit'] for x in initial),n=len(rows),capped=sum(x['finish']=='length' for x in initial),
         tokens=sum(x['used'] for x in initial),parsed=sum(x['pred'] is not None for x in initial))
    a='repeat-64';b='fifo-64'
    main=compare(rows,a,b);main['passed']=main['net']>0 and main['p']<.05
    full=pair(rows,a,b,full=True)
    robust=pair(rows,a,b,field='strict')
    sec={f'{x}_vs_{y}':compare(rows,x,y) for x,y in [(a,'random-64'),(a,'tail-64'),('live-64',a)]}
    holm(sec)
    explore={};rates={}
    for t in BUDGETS:
        for m in ('short',*METHODS):
            c=m if m=='short' else f'{m}-{t}'
            rates[f'{m}-{t}']=agg[c]['correct']*60/(8*t)
        for m,n in [('tail','direct'),('tail','short'),('short','direct'),('repeat','fifo'),
                    ('live','fifo'),('fifo','tail'),('live','tail'),('repeat','short')]:
            x,y=[u if u=='short' else f'{u}-{t}' for u in (m,n)]
            if (x,y)!=(a,b):explore[x+'_vs_'+y]=compare(rows,x,y)
    eligible={k:v for k,v in rows.items() if v['eligible']}
    groups={}
    for attr in ['source','repeat','domain']:
        groups[attr]={str(val):stratum([v for v in eligible.values() if v[attr]==val])
                      for val in sorted(set(v[attr] for v in eligible.values()))}
    transfer={}
    for t in BUDGETS:
        fifo=f'fifo-{t}'
        for m in ['repeat','random','live','tail']:
            c=f'{m}-{t}';groups2={}
            for aa,bb in [(False,False),(True,False),(False,True),(True,True)]:
                sub=[v for v in eligible.values() if v[c]['admitted']==aa and v[fifo]['admitted']==bb]
                groups2[f'{int(aa)}{int(bb)}']=dict(n=len(sub),policy=sum(v[c]['hit'] for v in sub),
                    fifo=sum(v[fifo]['hit'] for v in sub),cost=sum(v[c]['used'] for v in sub),
                    fifo_cost=sum(v[fifo]['used'] for v in sub))
            transfer[c]=groups2
    return rows,dict(initial=first,eligible=len(eligible),cells=agg,primary=main,full=full,strict=robust,
        secondary=sec,exploratory=explore,per_allocated_die_minute=rates,groups=groups,transfer_vs_fifo=transfer)

def audit(write=False):
    rows,tab=build()
    hw=resources()
    for name,x in [('scored',rows),('summary',tab),('hardware',hw),('queue_flows',study(rows)),
                   ('sensitivity',sensitivity(rows)),('diagnostics',diagnose(rows))]:
        f=E/(name+'.json')
        if write and not f.exists():save(f,x)
        assert x==get(f),name
    print('PASS accounting, scores, paired outcomes, Holm correction and hardware')
    print(tab['initial'],'eligible',tab['eligible'])
    for c,z in tab['cells'].items():
        print(c,z['correct'],z['parsed'],z['strict'],z['cost']['charged'],z['cost']['over'])
    print('primary',tab['primary'])
    print('hardware',{k:{x:y for x,y in v.items() if x!='dies'} for k,v in hw.items()})

if __name__=='__main__':
    verify()
    audit('--write' in sys.argv)
