"""No labels. Require an audited real train pilot before official evaluation."""
from p0g.worker import dev_questions
from p0g.check import *
import sys
def collect():
    check_hashes(G/'dev.sha256')
    record={}
    for d in DIES:
        root=folder(-1,d)
        assert verified(root/'complete.json')
        meta=get(root/'complete.json')
        assert meta['block']==-1 and meta['die']==d and meta['n']==8 and meta['chunks']==1
        assert meta['files']==['initial0.json']+['0-'+a+'.json' for a in TEST]
        assert all(verified(root/f) for f in meta['files'])
        z=get(root/'initial0.json')
        initial_check(z,dev_questions(d),-1,d,0)
        b,=groups(z['rows'])
        opened=sum(OPEN in r['tokens'] and CLOSE not in r['tokens'] for r in b.values())
        assert len(b)==meta['trigger'] and opened
        counts={}
        for a in TEST:
            s=get(root/f'0-{a}.json')
            counts[a]=validate(s,b,-1,d,0,a)
            if a=='progress':
                assert len(s['marks'])>=2 and max(s['busy'])>len(b) and s['events']
                assert any(x['index']>0 and x['prefix_n'] and x['cached'] for x in s['requests'].values())
        record[str(d)]=dict(n=8,trigger=len(b),open=opened,checks=counts,
             hashes={f:checksum(root/f) for f in meta['files']+['complete.json']})
    return record
if __name__=='__main__':
    data=collect()
    if sys.argv[1]=='seal' and not (G/'gate.json').exists():sealed(G/'gate.json',data)
    assert verified(G/'gate.json') and get(G/'gate.json')==data
    print('TRAIN GATE PASS',sum(x['trigger'] for x in data.values()),'triggered, 8 devices x',len(TEST),'timed arms')
