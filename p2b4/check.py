"""Independent validation from sampled token IDs and recorded clocks. No model or NPU."""
from collections import Counter
from functools import lru_cache
from bisect import bisect_left,bisect_right
from p0d.verify import verify_prompt,check_hashes
from p0e.verify import boundary
from p2b4.core import *
from p2b4.review import reconstruct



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

@lru_cache(maxsize=3)
def excluded(s):
    return {k for k,v in tok(s).get_added_tokens_decoder().items() if v.special}
@lru_cache(maxsize=50000)
def brace(s,token):return '}' in decode(s,[token])

def ticks_of(v):
    return [i for start,n in v['spans'] for i in range(start,start+n)]

def validate(s,z,base,w,d,j,a):
    assert z["stage"]==s and 0<=z["encoded"]<=z["cut"]
    assert (z['block'],z['die'],z['chunk'],z['arm'])==(w,d,j,a)
    limit=LIMIT
    assert z['limit']==limit and 0<=z['cut']<=z['seconds']
    assert all(0<t<limit for t in MARKS[a])
    assert z['prewarm']==0 and 0<z['encoded']<=z['main_at']
    ticks=z['steps'];busy=z['busy'];requests=z['requests']
    assert ticks==sorted(ticks) and len(busy)==len(ticks)
    assert not ticks or 0<=ticks[0]<=ticks[-1]<=z['cut']
    assert [m['scheduled'] for m in z['marks']]==list(MARKS[a][:len(z['marks'])])
    active=[0]*(len(ticks)+1);counts=Counter();natural={};shots={};per_item=Counter()
    for ri,(rid,v) in enumerate(requests.items()):
        k=v['k'];i=v['index'];ids=v['tokens'];x=base[k];prior=encode(s,prompt(s,x['q']))
        start,end=v['enter'],v['exit'];f=v['finish']
        assert v['admit']>=0 and rid=='f'+str(ri) and 0<=start<=end<=len(ticks)
        assert (ticks[start-1] if start else 0)<=v['admit']<=(ticks[start] if start<len(ticks) else z['cut'])
        active[start]+=1;active[end]-=1
        step=ticks_of(v)
        assert len(step)==len(ids)<=v['cap'] and step==sorted(set(step))
        if step:
            assert start<=step[0]<=step[-1]<end and 0<=v['cached']<v['prompt']
        assert decode(s,ids)==v['text'] and f in ('stop','closed','length','cancel')
        if f=='length':assert len(ids)==v['cap']
        if f=='cancel':assert end==len(ticks) and z['cut']>=limit
        assert not x['tokens']
        if f=='closed':assert i>=0 and step[-1]+1==end
        per_item[k]+=len(ids)
        if i==-1:
            assert k not in natural and f!='closed' and v['prefix_n']==0
            assert z['encoded']<=z['main_at']<=v['admit']
            verify_prompt(v,prior,x['seed']+1,cap(a))
            natural[k]=(v,step,rid)
        else:
            assert 0<=i<len(z['marks']) and (k,i) not in shots
            mark=z['marks'][i]
            assert mark['step']==start and mark['t']<=v['admit']<=mark['end']
            tail=[]
            if k in natural:
                nr,nt,_=natural[k]
                use=start
                tail=nr['tokens'][:bisect_left(nt,use)]
                if tail and tail[-1] in excluded(s):tail=tail[:-1]
            assert len(tail)==v['prefix_n']
            body=pre(s)+decode(s,x['tokens']+tail)
            opened=body.rfind('<think>')>body.rfind('</think>')
            cue=encode(s,('</think>' if opened else '')+'\n\n'+r'\boxed{')
            verify_prompt(v,prior+tail+cue,x['seed']+2+MARKS[a][i]//8,SHORT)
            assert (boundary(v['text']) is not None)==(f=='closed')
            assert boundary(decode(s,ids[:-1])) is None
            shots[k,i]=rid;per_item[k]+=len(cue)
        counts[f]+=1
    assert all(x<=MAX_TOKENS for x in per_item.values())
    concurrent=0
    for idx,n in enumerate(busy):
        concurrent+=active[idx]
        assert concurrent==n and 0<n<=len(base)*2
    assert concurrent+active[-1]==0
    assert list(natural)==list(base)
    assert all(x['admit']>=z['encoded'] for x in requests.values())
    expected_n={}
    for k,(v,seq,rid) in natural.items():
        hist=base[k]['tokens'];ids=v['tokens'];prior=None
        if r'\boxed' not in decode(s,hist+ids):continue
        for n,x in enumerate(ids,1):
            if not brace(s,x):continue
            p=outside(pre(s)+decode(s,hist+ids[:n]))
            if p is not None and p!=prior:
                expected_n[rid,n]=p;prior=p
    emitted={};latest={};natural_at={};prev=0
    accepted,records=reconstruct(s,a,z)
    for no,(ts,rid,n,p) in enumerate(z['events']):
        assert prev<=ts<=limit and ts<=z['cut'] and (rid,n) not in emitted
        prev=ts;v=requests[rid];k=v['k'];i=v['index']
        step=ticks_of(v)[n-1]
        assert ticks[step]<=z['choices'][no][0]<=ts<=(ticks[step+1] if step+1<len(ticks) else z['cut'])
        if i<0:
            assert expected_n[rid,n]==p
            natural_at.setdefault(k,ts)
        else:
            assert k not in natural_at and answer(v['text'])==p and n==len(v['tokens'])
        assert p is not None
        emitted[rid,n]=p
        if no in accepted:latest[k]=accepted[no]
    assert latest==z['final']
    for (rid,n),p in expected_n.items():
        if (rid,n) not in emitted:
            assert ticks_of(requests[rid])[n-1]==len(ticks)-1 and z['cut']>=limit
    for (k,i),rid in shots.items():
        v=requests[rid]
        if answer(v['text']) is None or (rid,len(v['tokens'])) in emitted:continue
        last=ticks_of(v)[-1]
        assert (last==len(ticks)-1 and z['cut']>=limit) or natural_at.get(k,1e8)<=(ticks[last+1] if last+1<len(ticks) else z['cut'])
    for idx,m in enumerate(z['marks']):
        assert idx==m['index'] and m['scheduled']<=m['t']<=m['end']<=z['cut']
        assert m['active']==sum(v['enter']<=m['step']<v['exit'] and v['index']<idx for v in requests.values())
        assert (ticks[m['step']-1] if m['step'] else 0)<=m['t']<=(ticks[m['step']] if m['step']<len(ticks) else z['cut'])
        want=[k for k in base if natural_at.get(k,1e8)>m['t']]
        assert list(m['decisions'])==want
        taken=[]
        for k in want:
            v,nt,_=natural[k]
            ids=v['tokens'][:bisect_left(nt,m['step'])]
            if ids and ids[-1] in excluded(s):ids.pop()
            t=pre(s)+decode(s,ids)
            after=t.rsplit('</think>',1)
            phase='inside' if '<think>' in after[-1] else ('closed' if len(after)==2 else 'unknown')
            prior=any(requests[rid]['k']==k and ts<=m['t'] and requests[rid]['index']<idx
                      for no,(ts,rid,n,ans) in enumerate(z['events']) if no in accepted)
            need=phase=='inside' or a not in {'guard7','fallback'} or (not prior and a=='fallback')
            assert m['decisions'][k]==[len(ids),phase,prior,need]
            if need:taken.append(k)
        assert m['keys']==taken==[k for k,i in shots if i==idx]
    assert len(z['marks'])==len(MARKS[a]) or len(natural_at)==len(base)
    return dict(records=records,counts=dict(counts),tokens=sum(per_item.values()),n=len(base),events=len(emitted),per_item=dict(per_item))
