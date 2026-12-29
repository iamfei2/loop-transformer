"""Allocate the two new splits once. Confirm question file has no answer, source or type."""
from p2b4.prepare import STATE,R,SEED,get,save,checksum,REV,SRC,HASHES,file
from p2b4.numeric import number
from collections import Counter
import hashlib,random

COUNTS={'cn_k12':768,'olympiads':192}
def commit_file(p,obj):
    assert p.resolve()==p.cwd()/p
    if not p.exists():save(p,obj)
    assert get(p)==obj
    return checksum(p)

def build():
    pool=STATE/'pool.json'
    p=get(pool)
    rng=random.Random(SEED)
    used=set()
    meta=dict(source=SRC,revision=REV,partition='train',seed=SEED,historical_prompts=p['history'],
              historical_ids=p['ids'],pool_sha256=checksum(pool),
              files={file(i).name:s for i,s in enumerate(HASHES)},splits={})
    for part in ('confirm','calib'):
        rows=[];labels={};sources={}
        for kind in (['int','frac'] if part=='confirm' else ['frac']):
            for src,n in COUNTS.items():
                vals=p['rows'][kind+'-'+src]
                start=0 if part=='confirm' else n
                block=vals[start:start+n]
                assert len(block)==n
                for k,q,v in block:
                    assert k not in used and number(v)==v and ('/' in v)==(kind=='frac')
                    rows.append(dict(id=k,q=q));labels[k]=v;sources[k]=src;used.add(k)
        rng.shuffle(rows)
        order=[[r['id'],sources[r['id']],hashlib.sha256(r['q'].encode()).hexdigest()] for r in rows]
        digests={name:commit_file(STATE/f'{part}-{name}.json',value) for name,value in [('questions',rows),('labels',labels)]}
        meta['splits'][part]=dict(n=len(rows),sources=dict(Counter(sources.values())),order=order,sha256=digests)
        print(part,len(rows),meta['splits'][part]['sources'])
    print('manifest',commit_file(R/'manifest.json',meta))
if __name__=='__main__':build()
