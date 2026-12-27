"""Independent batch replay without model weights. No labels during smoke or in workers."""
from p1.core import *
from p1.check import validate,initial_check,check_hashes
from p0g.score import canonical
from p0f.analysis import at
import sys

def replay(s,w,d,y=None):
    root=folder(s,w,d)
    def read(f):
        assert verified(root/f)
        return get(root/f)
    meta=read('complete.json')
    batch=panel(s,w,d)
    files=[];stats=[];rows={}
    if s=='e2e':rows={x['id']:dict(x,tokens=[]) for x in batch}
    elif s=='long':rows=inherited(batch,w,d)
    else:
        for i,start in enumerate(range(0,len(batch),48)):
            f=f'initial{i}.json';files.append(f);z=read(f)
            assert (z['block'],z['die'],z['part'])==(w,d,i) and z['seconds']>0
            assert list(z['rows'])==[x['id'] for x in batch[start:start+48]]
            rows.update(z['rows'])
            stats.append(dict(arm='initial',n=len(z['rows']),seconds=z['seconds'],peak=z['peak']))
    initial_check(s,rows,batch)
    gs=groups(s,rows)
    assert (meta['stage'],meta['block'],meta['die'],meta['n'],meta['chunks'],meta['trigger'])==(s,w,d,len(batch),len(gs),sum(map(len,gs)))
    if w<0:assert len(gs)==1 and y is None
    rec={}
    if y is not None:
        rec={x['id']:dict(id=x['id'],seed=w,source=x['source'],arms={},
            initial=int(canonical(rows[x['id']].get('parsed'))==y[x['id']]),
            prefix_tokens=len(rows[x['id']]['tokens'])) for x in batch}
    for j,b in enumerate(gs):
        for a in (['progress'] if w<0 else arms(s,w,d,j)):
            f=f'{j}-{a}.json';files.append(f)
            z=read(f)
            v=validate(s,z,b,w,d,j,a)
            req=z['requests']
            if s=='e2e':
                assert 0<z['encoded']<=z['main_at']
                assert all(x['admit']>=z['encoded'] for x in req.values())
            if w<0:
                assert len(z['marks'])>=2 and max(z['busy'])>len(b) and z['events']
                assert any(x['index']>0 and x['prefix_n'] and x['cached'] for x in req.values())
            if rec:
                for k in b:
                    rec[k]['arms'][a]=dict(events=[],natural=0,tokens=v['per_item'].get(k,0))
                for x in req.values():
                    if x['index']==-1:rec[x['k']]['arms'][a]['natural']=len(x['tokens'])
                for t,rid,n,p in z['events']:
                    r=req[rid];k=r['k']
                    rec[k]['arms'][a]['events'].append([t,int(canonical(p)==y[k]),r['index']])
                for k in b:
                    last=at(rec[k]['arms'][a]['events'],z['limit'])
                    assert last==(int(canonical(z['final'][k])==y[k]) if k in z['final'] else None)
            stats.append(dict(arm=a,n=len(b),chunk=j,requests=len(req),seconds=z['seconds'],deadline=z['limit'],
                charged=v['tokens'],peak=z['peak'],prewarm=z['prewarm'],encoded=z['encoded'],events=v['events'],
                prompt=sum(x['prompt'] for x in req.values()),cached=sum(x['cached'] or 0 for x in req.values()),
                counts=v['counts'],marks=[m['t'] for m in z['marks']]))
    assert files==meta['files']
    return dict(d=d,w=w,stage=s,rows=list(rec.values()),stats=stats,hashes={f:checksum(root/f) for f in files+['complete.json']})
def gate(s):
    check_hashes(R/'engine.sha256')
    data=[replay(s,-1,d) for d in DIES]
    f=R/f'{s}-gate.json'
    if not f.exists():save(f,data)
    assert get(f)==data
    print('TRAIN PASS',s,len(data),flush=True)
if __name__=='__main__':
    assert sys.argv[1]=='gate' and sys.argv[2] in PLAN
    gate(sys.argv[2])
