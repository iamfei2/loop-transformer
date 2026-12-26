"""Independent check of P0-E ranking, queue trace, token budgets and released answers."""
from collections import Counter
import sys,random
from p0e.check_initial import dataset,initial
from p0e.core import E,get,DIES,schedule,CELLS
from p0d.verify import check_hashes,decode,integer,cue,special,verify_prompt

def repeated(ids):
    x=ids[-1024:]
    return max(Counter(zip(*(x[i:] for i in range(20)))).values(),default=0)>=4

def boundary(text):
    level=0
    for j,ch in enumerate(text):
        level+=(ch=='{')-(ch=='}')
        if level<0:return j
    return None

def answer(text):
    j=boundary(text)
    if j is None or r'\boxed' in text[:j+1]:return None
    return integer(r'\boxed{'+text[:j+1])

def stream(p,ids,limit,lo,hi,slots):
    ticks=p['steps'];v=p['rows'];entered=list(v)
    assert entered==ids[:len(v)] and p['slots']==slots and p['until']==limit
    assert lo<=p['begin']<=p['cut']<=p['end']<=hi
    assert ticks==sorted(ticks) and len(ticks)==len(p['busy'])
    if ticks:assert p['begin']<=ticks[0]<=ticks[-1]<=p['cut']
    if len(v)<len(ids) or any(x['finish']=='cancel' for x in v.values()):assert p['cut']>=limit
    events=[0]*(len(ticks)+1)
    for k,x in v.items():
        a=x['enter'];b=x['exit']
        assert 0<=a<=b<=len(ticks)
        assert (ticks[a-1] if a else p['begin'])<=x['admit']<=(ticks[a] if a<len(ticks) else p['cut'])
        events[a]+=1;events[b]-=1
        assert x['finish'] in ['closed','cancel','repeat','stop','length']
        if x['finish']=='cancel':assert b==len(ticks)
        if x['finish']=='length':assert len(x['tokens'])==x['cap']
        assert len(x['tokens'])<=x['cap'] and x['text']==decode(x['tokens'])
        if x['tokens']:
            assert 0<=x['cached']<x['prompt'] and x['admit']<=x['first']<=x['last']<=p['cut']
            assert x['first'] in ticks[a:b] and x['last'] in ticks[a:b]
            assert len(x['tokens'])<=b-a
            if x['finish']!='cancel':assert x['last']==ticks[b-1]
        else:assert x['first'] is x['last'] is None
    assert [x['enter'] for x in v.values()]==sorted(x['enter'] for x in v.values())
    level=total=0
    entry=Counter(x['enter'] for x in v.values())
    for j,c in enumerate(p['busy']):
        level+=events[j];total+=entry[j]
        assert c==level and 0<c<=slots
        if total<len(ids) and c<slots:assert j==len(ticks)-1 and ticks[j]>=limit
    assert level+events[-1]==0

def check(z,d,cell,rows,keys):
    m=cell.split('-')[0]; t=16 if m=='short' else int(cell.split('-')[1])
    assert z['cell']==cell and z['limit']==t and z['die']==d and z['prewarm']>0
    assert list(z['published'])==keys and 0<=z['route_s']<=z['natural_at']<=z['seconds']
    skip=[k for k in keys if repeated(rows[k]['tokens'])] if m in ('repeat','live','random') else []
    if m=='random':
        pool=set(random.Random(91857+d).sample(keys,len(skip)))
        skip=[k for k in keys if k in pool]
    assert skip==z['skipped']
    parts=z['parts']
    assert list(parts)==(['short'] if m=='short' else ['natural'] if m=='direct' else ['natural','short'])
    natural={};tails={};short={};spent=Counter()
    if 'natural' in parts:
        a=parts['natural']
        stream(a,[k for k in keys if k not in skip],t-(.5 if m=='direct' else 3.5),z['route_s'],
               z['natural_at'],len(keys) if m in ('direct','tail') else 24)
        for k,v in a['rows'].items():
            r=rows[k]; ids=v['tokens'];prior=r['tokens']
            verify_prompt(v,r['prompt']+prior,r['seed']+1,2048 if m=='direct' else 2010)
            assert v['finish']!='closed'
            if m=='live':
                stop=next((j for j in range(128,len(ids)+1,128) if repeated(prior+ids[:j])),None)
                if stop is not None:
                    assert stop==len(ids) and v['finish'] in ('repeat','stop')
                else:assert v['finish']!='repeat'
            else:assert v['finish']!='repeat'
            natural[k]=integer(decode(prior+ids));spent[k]+=len(ids)
            tails[k]=ids[:-1] if ids and ids[-1] in special else ids
    if 'short' in parts:
        s=parts['short']
        stream(s,[k for k in keys if natural.get(k) is None],t-.5,z['natural_at'],z['seconds'],len(keys))
        for k,v in s['rows'].items():
            r=rows[k]
            verify_prompt(v,r['prompt']+r['tokens']+tails.get(k,[])+cue,r['seed']+2,16)
            assert v['finish']!='repeat'
            assert (boundary(v['text']) is not None)==(v['finish']=='closed')
            assert boundary(decode(v['tokens'][:-1])) is None
            short[k]=answer(v['text']);spent[k]+=22+len(v['tokens'])
    for k in keys:
        assert spent[k]<=2048
        n=natural.get(k) if z['natural_at']<=t else None
        b=short.get(k) if z['seconds']<=t else None
        br='natural' if n is not None else 'short' if b is not None else 'none'
        assert z['published'][k]==dict(pred=n if n is not None else b,branch=br),(d,cell,k)
    return sum(spent.values())

def verify(partial=False):
    check_hashes(E/'queue.sha256')
    qs=dataset()
    count=Counter()
    for d in DIES:
        r=E/str(d);rows,keys=initial(qs,d)
        count['eligible']+=len(keys)
        if partial and not (r/'queue-smoke.json').exists():continue
        sm=get(r/'queue-smoke.json')
        assert sm['cue']==cue and sm['short']['rows']['a']['finish']=='closed'
        assert sm['short']['rows']['a']['cached']>0 and sm['cancel']['rows']['a']['finish']=='cancel'
        assert len(sm['refill']['rows'])==3 and set(sm['refill']['busy'])=={1}
        last=0
        for cell in schedule(d):
            p=r/(cell+'.json')
            if partial and not p.exists():continue
            z=get(p)
            try:cost=check(z,d,cell,rows,keys)
            except Exception:
                print('failed',d,cell)
                raise
            assert z['t']>last;last=z['t']
            count.update(cells=1,charged=cost,requests=sum(len(v['rows']) for v in z['parts'].values()))
        if not partial:
            st=get(r/'status.json')
            assert st['phase']=='COMPLETE' and st['n']==len(keys)
    print('PASS raw token reconstruction, first closure, queue admission, stopping, time, charge',dict(count))
    if not partial:
        assert count['cells']==152
        for phase in ['initial','queue']:
            assert (E/(phase+'.log')).read_text().splitlines()[-1]=='exit=0'
        if (E/'SHA256SUMS').exists():print('PASS hashes',check_hashes(E/'SHA256SUMS'))
if __name__=='__main__':verify('--partial' in sys.argv)
