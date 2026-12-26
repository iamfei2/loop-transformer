from followup.allocate import *
from followup.design import *
from followup.cost import read_new
from prepare import parse
class Audit:
    def __init__(self):self.seen=0
    def __getitem__(self,index):
        assert self.seen==index and index<8
        self.seen+=1
        return (None if index==0 else '2',100)
def check():
    assert vote([('1',1),('2',1)])=='1'
    assert vote([(None,1000),('2',1)])=='2'
    assert state([(None,2048)])==(1,-1,3)
    model=fit([('1',[('1',10),(None,2048)]*16)])
    for method in METHODS:
        for budget in (1,2,3,4,8):
            ts=[Audit() for _ in range(11)]
            n=allocate(ts,budget,method,model)
            assert [x.seen for x in ts]==n
            assert sum(n)==(min(budget,2) if method=='retry_stop' else budget)*len(ts)
            if method=='uniform':assert n==[budget]*len(ts)
    assert parse(r'$\boxed{10}$, then \boxed{-1}')=='-1'
    print('budget, tie, observation visibility and retry tests passed')
    print('checked complete blocks',len(read_new(True)[1]))
if __name__=='__main__':check()
