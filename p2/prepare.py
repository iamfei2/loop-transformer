"""NuminaMath train only. Deduplicate by ID and historical prompt before splitting."""
from p0f.prepare import historical,bank,file,HASHES,SRC,REV,good,keep,F
from p1.core import DATA,get,save,checksum,encode
import random,re,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import pyarrow.parquet as pq
R=Path('runs/p2')
LOCAL=Path('.runtime/p2')
def candidates():
    used={x['id'] for x in historical()+get(F/'questions.json')}
    groups=defaultdict(list)
    for i in range(3):
        f=file(i)
        assert f.resolve()==Path.cwd()/f and hashlib.sha256(f.read_bytes()).hexdigest()==HASHES[i]
        pos=0
        for batch in pq.ParquetFile(f).iter_batches(4096):
            for j,x in enumerate(batch.to_pylist()):
                k=f'{i}/{pos+j}'
                if k in used or not good(x):continue
                t=x['problem'].strip();y=x['answer'];s=x['solution']
                if not keep(t,y) or re.search(r'##|\.jpg|\.png|https?://',s[-300:],re.I):continue
                if not re.search(r'(?<![0-9])'+re.escape(y)+r'(?![0-9])',s[-130:]):continue
                if max(len(encode(model,t)) for model in ('e2e','r1'))>256:continue
                groups[x['source']].append((k,t,y,x['problem_type']))
            pos+=batch.num_rows
        print('train',i,{k:len(v) for k,v in groups.items()})
    return groups

SPLITS=dict(dev=384,confirm=576,train=4096,valid=1024)
RATIO=dict(olympiads=5,aops_forum=8,cn_k12=19)
SEED=790621
def build(groups):
    b=bank()
    for path in (F/'questions.json',DATA/'questions.json'):
        for x in get(path):b.insert(x['q'],False)
    exclusions=len(b.exact)
    rng=random.Random(SEED)
    rows={k:[] for k in SPLITS};labels={k:{} for k in SPLITS}
    rejected=Counter()
    for src,weight in RATIO.items():
        rng.shuffle(groups[src])
        it=iter(groups[src])
        for name,n in SPLITS.items():
            for _ in range(n*weight//sum(RATIO.values())):
                for k,t,y,domain in it:
                    if b.insert(t):break
                    rejected[src]+=1
                else:raise RuntimeError(('insufficient',src,name))
                rows[name].append(dict(id=k,q=t,source=src,domain=domain))
                labels[name][k]=y
        print(src,'rejected',rejected[src])
    used={x['id'] for x in historical()+get(F/'questions.json')}
    ids=[x['id'] for items in rows.values() for x in items]
    assert len(ids)==len(set(ids))==sum(SPLITS.values()) and not used.intersection(ids)
    meta=dict(dataset=SRC,revision=REV,partition='train',license='apache-2.0',row_index='zero-based shard/row',
              seed=SEED,sources={file(i).name:HASHES[i] for i in range(3)},excluded_ids=len(used),
              historical_prompts=exclusions,rejected_duplicate=dict(rejected),splits={})
    for name,n in SPLITS.items():
        rng.shuffle(rows[name])
        assert len(rows[name])==len(labels[name])==n
        parts={}
        for what,v in [('questions',rows[name]),('labels',labels[name])]:
            p=LOCAL/f'{name}-{what}.json'
            if not p.exists():save(p,v)
            assert get(p)==v
            parts[what]=checksum(p)
        meta['splits'][name]=dict(n=n,sha256=parts,sources=dict(Counter(x['source'] for x in rows[name])),
            order=[[x['id'],x['source'],hashlib.sha256(x['q'].encode()).hexdigest()] for x in rows[name]])
    path=R/'manifest.json'
    if not path.exists():save(path,meta)
    assert get(path)==meta
    print('PASS',checksum(path),SPLITS)
if __name__=='__main__':build(candidates())
