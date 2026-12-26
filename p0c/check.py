from p0c.core import *
from p0c.run import make_prompt
def check():
    assert inputs()=={n:get(R/(n+'.json')) for n in ('fresh','dev','labels','eligible')}
    assert all(set(r)=={'id','q','seed'} for r in get(R/'fresh.json'))
    for d in DIES:
        assert len(inherited(d))==len(get(R/'dev.json')[d-8::8])
        assert set(order(d))==set(ARMS)
    b=[3,5];prior=[42]*2048;cue=[11,11,11]
    for name,ids,n in [('initial',b,2048),('restart',b,2048),('continue',b+prior,2048),
                       ('finish',b+prior+cue,2045),('early',b+prior[:1792]+cue,253)]:
        assert make_prompt(b,prior,cue,name)==(ids,n)
    print('PASS input partitions, exact token paths and prompt charges')
if __name__=='__main__':check()
