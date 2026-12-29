"""Extract checked decision histories for development only. No new confirmation labels."""
from p2b4.core import *
from p2b4.numeric import number
from p2b4.ranker import candidate
from p2b3 import core as old
from p2b3.check import validate
from p2b3.worker import smoke_gate
from p0f.analysis import unpack,compress
from followup.verify import check_hashes
import sys
from collections import Counter

def calibration_gold(kind):
    assert kind in ('legacy','calib')
    f='confirm' if kind=='legacy' else 'calib'
    root,cache=(old.R,old.STATE) if kind=='legacy' else (R,STATE)
    meta=get(root/'manifest.json')['splits'][f]
    path=cache/f'{f}-labels.json'
    assert checksum(path)==meta['sha256']['labels']
    labels=get(path)
    assert len(labels)==960 and all(number(v)==v and ('/' in v)==(kind=='calib') for v in labels.values())
    ids=[x[0] for x in meta['order']]
    assert set(ids)==set(labels)
    rng=random.Random('P2B4-heldout-'+kind)
    rng.shuffle(ids)
    return labels,set(ids[:192])

def paths(s,kind,w,d):
    if kind=='legacy':return old.folder(s,'confirm',w,d),old.panel('confirm',w,d)
    assert kind=='calib'
    return folder(s,kind,w,d),panel(kind,w,d)

def extract(s,kind):
    gold,dev=calibration_gold(kind)
    rows=[];digests={};stats=Counter()
    if kind=='legacy':
        check_hashes(old.R/'confirm.sha256')
        refs={(p['w'],p['d']):p['hashes'] for p in unpack(old.R/f'confirm-{s}.json.gz')['packs']}
    for w in range(3):
        for d in DIES:
            root,batch=paths(s,kind,w,d)
            assert verified(root/'complete.json')
            meta=get(root/'complete.json')
            part='confirm' if kind=='legacy' else kind
            assert [meta[k] for k in ('stage','part','block','die','n')]==[s,part,w,d,120]
            assert len(groups(batch))==5
            if kind=='calib':assert meta['files']==[f'{j}-confidence.json' for j in range(5)]
            for j,b in enumerate(groups(batch)):
                fname=f'{j}-confidence.json'
                f=root/fname
                assert verified(f)
                digests[str(f)]=checksum(f)
                if kind=='legacy':assert refs[w,d][fname]==digests[str(f)]
                z=get(f)
                v=validate(s,z,b,w,d,j,'confidence')
                smoke_gate(z,b)
                stats.update(batches=1,seconds=z['seconds'],tokens=v['tokens'],events=v['events'])
                req=z['requests']
                nat={r['k']:r['tokens'] for r in req.values() if r['index']==-1}
                traces={k:[] for k in b}
                for t,rid,n,p in z['events']:
                    r=req[rid];k=r['k'];i=r['index']
                    body=pre(s)+decode(s,nat[k][:r['prefix_n']]) if i>=0 else ''
                    c=candidate(p,i,body,n,len(traces[k]),r['prob']) if i>=0 else None
                    traces[k].append([t,int(number(p)==gold[k]),i,c,body[-1024:] if c else ''])
                    if c:stats['scalar']+=1
                for k in b:
                    rows.append(dict(id=k,kind=kind,dev=k in dev,seed=w,log=traces[k]))
        print(s,kind,w,len(rows),flush=True)
    assert len({(r['id'],r['seed']) for r in rows})==len(rows)==2880
    assert sum(r['dev'] for r in rows)==576
    return dict(rows=rows,hashes=digests,stats=dict(stats))

def private(s,kind):return STATE/f'{s}-{kind}.json.gz'

if __name__=='__main__':
    kind=sys.argv[1];assert kind in ('legacy','calib')
    for s in sys.argv[2:] or MODELS:
        assert s in MODELS
        data=extract(s,kind)
        p=private(s,kind)
        if not p.exists():compress(p,data)
        assert unpack(p)==data
        print(s,kind,data['stats'],checksum(p),flush=True)
