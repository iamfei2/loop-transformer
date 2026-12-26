from pathlib import Path
import random
from p0d.common import get,save,grade,DIES,CUE,digest,template
E=Path('runs/p0e')
BUDGETS=(16,32,64)
METHODS=('direct','fifo','repeat','tail','random','live')
CELLS=['short']+[f'{m}-{t}' for t in BUDGETS for m in METHODS]
def schedule(d):
    j=d-8
    order=[16,32,64]
    if j%2:order.reverse()
    z=j//2%3
    out=['short']
    for t in order[z:]+order[:z]:
        i=(j+BUDGETS.index(t)*2)%6
        out.extend(f'{METHODS[(i+k)%6]}-{t}' for k in [0,1,5,2,4,3])
    return out
def repeat(ids):
    b=ids[-1024:]; n={}
    for j in range(len(b)-19):
        gram=tuple(b[j:j+20])
        v=n.get(gram,0)+1
        if v==4:return True
        n[gram]=v
    return False
def route(m,keys,hist,d):
    if m not in ('random','repeat','live'):return []
    a=[k for k in keys if repeat(hist[k])]
    if m=='random':
        selected=set(random.Random(91857+d).sample(keys,len(a)))
        return [k for k in keys if k in selected]
    return a
def closed(s):
    depth=1
    for j,ch in enumerate(s):
        if ch=='{':depth+=1
        elif ch=='}':
            depth-=1
            if not depth:return s[:j+1]
    return None
def parse_short(s):
    v=closed(s)
    if not v or r'\boxed' in v:return None
    return grade(CUE+v)
def test():
    for d in DIES:assert sorted(schedule(d))==sorted(CELLS)
    assert len(CELLS)==19
    assert parse_short('13} or 6}')=='13' and parse_short(r'\text{14}} x')=='14'
    assert parse_short('4, 5}') is None and parse_short(r'1 \boxed{5}}') is None
    assert parse_short('4') is None and parse_short('-8}.')=='-8'
    assert repeat([0]*23) and not repeat([0]*22)
    assert repeat(list(range(20))*4) and not repeat(list(range(20))*3)
    assert not repeat([0]*50+list(range(1024)))
    print('PASS queue constants, repetition window and balanced closure')
if __name__=='__main__':test()
