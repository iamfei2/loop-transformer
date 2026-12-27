"""Local replay and independent technical gates. Uses only each completed split's labels."""
from p2.core import *
from p2.check import validate,check_hashes
from p2.worker import smoke_gate
from p2.trajectory import points
from p0g.score import canonical
from p0f.analysis import at
import sys

def labels(part):
    assert part!='smoke'
    meta=get(R/'manifest.json')['splits'];y={}
    for name in splits(part):
        p=STATE/f'{name}-labels.json'
        assert checksum(p)==meta[name]['sha256']['labels']
        vals=get(p)
        assert len(vals)==meta[name]['n'] and not set(vals)&set(y)
        assert all(canonical(v)==v for v in vals.values())
        y.update(vals)
    return y

def replay(s,part,w,d,y=None):
    root=folder(s,part,w,d)
    def read(f):
        assert verified(root/f),root/f
        return get(root/f)
    meta=read('complete.json')
    batch=panel(part,w,d)
    assert (meta['stage'],meta['part'],meta['block'],meta['die'],meta['n'])==(s,part,w,d,len(batch))
    assert (part=='smoke')==(y is None)
    rec={} if y is None else {x['id']:dict(id=x['id'],seed=w,source=x['source'],split=x['split'],arms={}) for x in batch}
    files=[];stats=[]
    for j,b in enumerate(groups(batch)):
        for a in order(schedule(s,part),w,d,j):
            f=f'{j}-{a}.json';files.append(f)
            z=read(f)
            v=validate(s,z,b,w,d,j,a)
            req=z['requests']
            if part=='smoke':smoke_gate(z,b)
            if rec:
                for k in b:rec[k]['arms'][a]=dict(events=[],natural=0,tokens=v['per_item'][k])
                for x in req.values():
                    if x['index']==-1:rec[x['k']]['arms'][a]['natural']=len(x['tokens'])
                for t,rid,n,p in z['events']:
                    r=req[rid];k=r['k']
                    rec[k]['arms'][a]['events'].append([t,int(canonical(p)==y[k]),r['index']])
                for k in b:
                    last=at(rec[k]['arms'][a]['events'],LIMIT)
                    assert last==(int(canonical(z['final'][k])==y[k]) if k in z['final'] else None)
                if part=='collect':
                    for k,pts in points(s,z,b,y).items():rec[k]['points']=pts
            stats.append(dict(arm=a,n=len(b),chunk=j,requests=len(req),seconds=z['seconds'],
                charged=v['tokens'],peak=z['peak'],encoded=z['encoded'],events=v['events'],
                prompt=sum(x['prompt'] for x in req.values()),cached=sum(x['cached'] or 0 for x in req.values()),
                cancelled_tokens=sum(len(x['tokens']) for x in req.values() if x['finish']=='cancel'),
                counts=v['counts'],marks=[m['t'] for m in z['marks']]))
    assert files==meta['files']
    return dict(d=d,w=w,stage=s,part=part,rows=list(rec.values()),stats=stats,
                hashes={f:checksum(root/f) for f in files+['complete.json']})
def smoke():
    data={s:[replay(s,'smoke',0,d) for d in DIES] for s in MODELS}
    f=R/'gate.json'
    if not f.exists():sealed(f,data)
    assert verified(f) and get(f)==data
    print('PASS smoke',len(data)*len(DIES))
def guard(part):
    assert part in ('dev','confirm','collect')
    assert verified(R/'gate.json')
    assert set(get(R/'gate.json'))==set(MODELS)
    if part!='dev':
        check_hashes(R/'dev.sha256')
        assert verified(R/'selection.json')
        for s in MODELS:schedule(s,'confirm')
    if part=='collect':check_hashes(R/'confirm.sha256')
if __name__=='__main__':
    if sys.argv[1]=='guard':guard(sys.argv[2])
    elif sys.argv[1]=='smoke':smoke()
    else:raise ValueError(sys.argv[1:])
