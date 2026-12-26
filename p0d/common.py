"""P0-D protocol constants. No reference answers are read by the online policy."""
from pathlib import Path
import json,hashlib
from p0c.format_check import relaxed
from p0c.core import DIES,CUE,template,save,get,norm
R=Path('runs/p0d')
CLOCK=64.
RESERVE=6.
GUARD=.5
POLICIES=('direct','rewind','tail','early')
CELLS=('hot-direct','cold-tail','hot-early','cold-rewind','hot-tail','cold-direct','hot-rewind','cold-early')
def order(d):
    j=d-8
    return [CELLS[(i+j)%8] for i in (0,1,7,2,6,3,5,4)]
def digest(ids):return hashlib.sha256(json.dumps(ids).encode()).hexdigest()
def grade(text):return relaxed(text)
def decide(mode,natural,short):
    if natural is not None:return 'natural',natural
    if mode!='direct' and short is not None:return 'short',short
    return 'none',None
def validate():
    assert len(CELLS)==8 and all(set(order(d))==set(CELLS) for d in DIES)
    assert all(len({order(d)[j] for d in DIES})==8 for j in range(8))
    assert len({(order(d)[j],order(d)[j+1]) for d in DIES for j in range(7)})==56
    for s,a in [(r'\boxed{n = 5}','5'),(r'\boxed{\textbf{(D)} \ 18}','18'),
                (r'\boxed{\textbf{(D)} \text{ 13}}','13'),(r'\boxed{9}\boxed{-12}','-12'),
                (r'\boxed{5}\boxed{',None),(r'\boxed{(B)}',None),(r'n=6',None),
                (r'\boxed{x=4/2}',None),(r'\boxed{2,3}',None),(r'\boxed{0}','0')]:
        assert grade(s)==a,(s,a)
    assert decide('early','0','1')==('natural','0') and decide('tail',None,'2')==('short','2')
    assert decide('direct',None,None)==('none',None)
    print('PASS balanced orders, integer extraction and fallback logic')
if __name__=='__main__':validate()
