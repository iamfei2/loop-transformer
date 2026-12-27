"""Independent validation from sampled token IDs and recorded clocks. No model or NPU."""
from collections import Counter
from functools import lru_cache
from bisect import bisect_left,bisect_right
from p0d.verify import special,decode,verify_prompt,check_hashes
from p0e.verify import boundary
from p0g.core import *

from p0d.verify import encode

def answer(text):
    end=boundary(text)
    if end is None:return None
    b=text[:end].strip()
    return b if b and all(y not in b for y in (r'\boxed','<think>','</think>')) else None

def outside(text):
    tail=text[text.rfind('</think>')+8:] if '</think>' in text else text
    if '<think>' in tail or r'\boxed' not in tail:return None
    t=tail.split(r'\boxed')[-1].lstrip()
    return answer(t[1:]) if t.startswith('{') else None

def initial_check(z,qs,w,d,i):
    assert (z['block'],z['die'],z['part'])==(w,d,i) and z['seconds']>0
    assert list(z['rows'])==[q['id'] for q in qs]
    for x in qs:
        row=z['rows'][x['id']]
        prompt='<|im_start|>user\n'+x['q']+' Solve the problem and present the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n'
        assert encode(prompt)==row['prompt'] and row['seed']==x['seed']
        assert 0<len(row['tokens'])<=2048 and row['finish'] in ('stop','length')
        if row['finish']=='length':assert len(row['tokens'])==2048
        assert decode(row['tokens'])==row['text'] and row['parsed']==outside(row['text'])

@lru_cache(maxsize=50000)
def brace(token):return '}' in decode([token])

def ticks_of(v):
    return [i for start,n in v['spans'] for i in range(start,start+n)]

def validate(z,base,w,d,j,a):
    assert (z['block'],z['die'],z['chunk'],z['arm'])==(w,d,j,a)
    limit=shock(w,d,j) if a.startswith('cut_') else budget(a)
    assert z['limit']==limit and 0<=z['cut']<=z['seconds']
    assert (z['prewarm']==0 if a.startswith('cold_') else z['prewarm']>0)
    ticks=z['steps'];busy=z['busy'];requests=z['requests']
    assert ticks==sorted(ticks) and len(busy)==len(ticks)
    assert not ticks or 0<=ticks[0]<=ticks[-1]<=z['cut']
    assert [m['scheduled'] for m in z['marks']]==list(PLAN[a][:len(z['marks'])])
    active=[0]*(len(ticks)+1);counts=Counter();natural={};shots={};per_item=Counter()
    for ri,(rid,v) in enumerate(requests.items()):
        k=v['k'];i=v['index'];ids=v['tokens'];x=base[k];prior=x['prompt']+x['tokens']
        start,end=v['enter'],v['exit'];f=v['finish']
        assert rid=='f'+str(ri) and 0<=start<=end<=len(ticks)
        assert (ticks[start-1] if start else 0)<=v['admit']<=(ticks[start] if start<len(ticks) else z['cut'])
        active[start]+=1;active[end]-=1
        step=ticks_of(v)
        assert len(step)==len(ids)<=v['cap'] and step==sorted(set(step))
        if step:
            assert start<=step[0]<=step[-1]<end and 0<=v['cached']<v['prompt']
        assert decode(ids)==v['text'] and f in ('stop','closed','length','known','cancel')
        if f=='length':assert len(ids)==v['cap']
        if f=='cancel':assert end==len(ticks) and z['cut']>=limit
        if f=='known':assert a.startswith(('known','cal')) and i==-1 and end==z['marks'][-1]['step']
        if f=='closed':assert i>=0 and step[-1]+1==end
        per_item[k]+=len(ids)
        if i==-1:
            assert a!='short' and k not in natural and f!='closed' and v['prefix_n']==0
            assert 0<=z['main_at']<=v['admit']
            verify_prompt(v,prior,x['seed']+1,cap(a))
            natural[k]=(v,step,rid)
        else:
            assert 0<=i<len(z['marks']) and (k,i) not in shots
            mark=z['marks'][i]
            assert mark['step']==start and mark['t']<=v['admit']<=mark['end']
            tail=[]
            if k in natural and a!='stale':
                nr,nt,_=natural[k]
                tail=nr['tokens'][:bisect_left(nt,start)]
                if tail and tail[-1] in special:tail=tail[:-1]
            assert len(tail)==v['prefix_n']
            body=decode(x['tokens']+tail)
            opened=body.rfind('<think>')>body.rfind('</think>')
            cue=encode(('</think>' if opened else '')+'\n\n'+r'\boxed{')
            verify_prompt(v,prior+tail+cue,x['seed']+2+i,SHORT)
            assert (boundary(v['text']) is not None)==(f=='closed')
            assert boundary(decode(ids[:-1])) is None
            shots[k,i]=rid;per_item[k]+=len(cue)
        counts[f]+=1
    assert all(x<=2048 for x in per_item.values())
    concurrent=0
    for idx,n in enumerate(busy):
        concurrent+=active[idx]
        assert concurrent==n and 0<n<=len(base)*2
    assert concurrent+active[-1]==0
    if a!='short' and (z['main_at'] is None or len(natural)!=len(base)):
        assert z['cut']>=limit and a.startswith('cut_')
    if a=='short':assert not natural and z['main_at'] is None
    expected_n={}
    for k,(v,seq,rid) in natural.items():
        hist=base[k]['tokens'];ids=v['tokens'];prior=None
        if r'\boxed' not in decode(hist+ids):continue
        for n,x in enumerate(ids,1):
            if not brace(x):continue
            p=outside(decode(hist+ids[:n]))
            if p is not None and p!=prior:
                expected_n[rid,n]=p;prior=p
    emitted={};latest={};natural_at={};prev=0
    for ts,rid,n,p in z['events']:
        assert prev<=ts<=limit and ts<=z['cut'] and (rid,n) not in emitted
        prev=ts;v=requests[rid];k=v['k'];i=v['index']
        step=ticks_of(v)[n-1]
        assert ticks[step]<=ts<=(ticks[step+1] if step+1<len(ticks) else z['cut'])
        if i<0:
            assert expected_n[rid,n]==p
            natural_at.setdefault(k,ts)
        else:
            assert k not in natural_at and answer(v['text'])==p and n==len(v['tokens'])
        assert p is not None
        emitted[rid,n]=p;latest[k]=p
    assert latest==z['final']
    for (rid,n),p in expected_n.items():
        if (rid,n) not in emitted:
            assert ticks_of(requests[rid])[n-1]==len(ticks)-1 and z['cut']>=limit
    for (k,i),rid in shots.items():
        v=requests[rid]
        if answer(v['text']) is None or (rid,len(v['tokens'])) in emitted:continue
        s=ticks_of(v)[-1]
        assert (s==len(ticks)-1 and z['cut']>=limit) or natural_at.get(k,1e8)<=(ticks[s+1] if s+1<len(ticks) else z['cut'])
    for idx,m in enumerate(z['marks']):
        assert idx==m['index'] and m['scheduled']<=m['t']<=m['end']<=z['cut']
        want=[k for k in base if natural_at.get(k,1e8)>m['t']]
        assert m['keys']==[k for k,i in shots if i==idx]
        assert m['keys']==want[:len(m['keys'])]
        if len(m['keys'])<len(want):assert m['end']>=limit
    if len(z['marks'])<len(PLAN[a]) and z['cut']<limit:assert len(natural_at)==len(base)
    return dict(counts=dict(counts),tokens=sum(per_item.values()),n=len(base),events=len(emitted))
