"""Frozen exploratory P0-B inputs and allocation trace."""
import hashlib, json, random, re, unicodedata
from pathlib import Path
from prepare import parse
ROOT=Path('runs/p0b')
DIES=range(8,16)
BATCHES=4
def load(f):return json.loads(Path(f).read_text())
def dump(f,d):
    t=f.with_suffix('.part')
    t.write_text(json.dumps(d,ensure_ascii=False)+'\n')
    t.replace(f)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(q):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',q)).casefold()
def design(d):
    rng=random.Random(19381+d)
    blocks=[(64,b,r) for b in [8,16,32,64,128] for r in range(2)]
    blocks.extend((256,b,0) for b in (8,64,128))
    rng.shuffle(blocks)
    trials=[]
    for length,b,r in blocks:
        actions=([(k,False,False) for k in (1,2,4,8)] if length==64 else
                 [(4,w,g) for w in (False,True) for g in (False,True)])
        rng.shuffle(actions)
        ctrl=(0,False,False)
        for pos,(k,w,g) in enumerate([ctrl,*actions,ctrl]):
            trials.append(dict(length=length,b=b,rep=r,pos=pos,k=k,warm=w,group=g))
    return trials
def make():
    import pyarrow.parquet as pq
    manifest=load('inputs/math/manifest.json')
    assert manifest['split']=='train'
    old=[x for s in ('calib','pilot','smoke') for x in load('inputs/'+s+'.json')]
    banned={key(x['q']) for x in old}|{key(x['raw_question']) for x in load('inputs/source.json')}
    pool={4:[],5:[]}
    for name,meta in sorted(manifest['files'].items()):
        p=Path('inputs/math')/(name+'.parquet')
        assert digest(p)==meta['sha256'] and '/train-' in meta['url']
        for i,row in enumerate(pq.read_table(p).to_pylist()):
            if row['level'] not in ['Level 4','Level 5']:continue
            level=int(row['level'][-1])
            q=row['problem'].strip()
            y=parse(row['solution'])
            if y is None or len(q)>650 or '[asy]' in q or key(q) in banned:continue
            banned.add(key(q))
            pool[level].append(dict(id=f'{name}/{i}',q=q,y=y,level=level))
    rng=random.Random(842968)
    selected=rng.sample(pool[4],64)+rng.sample(pool[5],192)
    rng.shuffle(selected)
    assert len(set(r['id'] for r in selected))==256
    assert not set(r['id'] for r in selected)&set(r['id'] for r in old)
    # Keep the answer and the difficulty label out of the inference process.
    for n,rows in [('hard',[dict(id=x['id'],q=x['q']) for x in selected]),
                   ('answers',[dict(id=x['id'],level=x['level'],y=x['y']) for x in selected]),
                   ('calib',[r['q'] for r in load('inputs/calib.json')]),
                   ('schedule',{str(d):design(d) for d in DIES})]:
        f=ROOT/(n+'.json')
        if f.exists():assert load(f)==rows
        else:dump(f,rows)
        print(n,len(rows),digest(f))
    print('eligible', {l:len(v) for l,v in pool.items()})
if __name__=='__main__':make()
