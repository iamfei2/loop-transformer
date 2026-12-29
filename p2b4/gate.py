"""Smoke evidence is reconstructed from the raw shards. No answer files are needed."""
from p2b4.core import *
from p2b4.worker import smoke_gate
from p2b4.check import validate,check_hashes
import sys

def complete(s,part):
    return all(verified(folder(s,part,w,d)/'complete.json') for w in range(ROUNDS[part]) for d in DIES)

def pack(s,part,w,d):
    root=folder(s,part,w,d)
    assert verified(root/'complete.json')
    meta=get(root/'complete.json')
    data=panel(part,w,d)
    assert (s,part,w,d,len(data))==tuple(meta[k] for k in ('stage','part','block','die','n'))
    batches=groups(data)
    assert meta['files']==[f'{j}-{a}.json' for j,_ in enumerate(batches) for a in order(schedule(s,part),w,d,j)]
    return root,batches,meta

def smoke():
    result={}
    for s in MODELS:
        result[s]=[]
        for d in DIES:
            root,batches,meta=pack(s,'smoke',0,d)
            assert len(batches)==1 and len(batches[0])==8
            p=root/'0-joint.json'
            assert verified(p)
            z=get(p);b=batches[0]
            v=validate(s,z,b,0,d,0,'joint');smoke_gate(z,b)
            records=v['records']
            n=sum(e['v']>=0 and e['i']>=0 for e in records)
            assert n>0 and all(len(e['d'])==8 for e in records)
            multi=sum(len(e['r'])>=2 for e in records)
            result[s].append(dict(die=d,batch=checksum(p),meta=checksum(root/'complete.json'),
                seconds=z['seconds'],tokens=v['tokens'],proposals=len(records),valid=n,contested=multi))
        assert sum(v['contested'] for v in result[s])>0
    f=R/'gate.json'
    if not f.exists():sealed(f,result)
    assert verified(f) and get(f)==result
    print('PASS smoke', {s:sum(p['contested'] for p in result[s]) for s in MODELS})

def guard():
    check_hashes(R/'frozen.sha256')
    assert verified(R/'gate.json')
    gate=get(R/'gate.json')
    for s in MODELS:
        assert complete(s,'calib') and complete(s,'smoke')
        assert [c['die'] for c in gate[s]]==list(DIES)
        for q in gate[s]:
            root=folder(s,'smoke',0,q['die'])
            assert checksum(root/'0-joint.json')==q['batch'] and checksum(root/'complete.json')==q['meta']
    assert get(R/'development.json')['train_ids']==1536
    print('PASS confirm prerequisites')

if __name__=='__main__':
    assert sys.argv[1] in ('smoke','guard')
    if sys.argv[1]=='smoke':smoke()
    else:guard()
