import json,re,random,hashlib
from pathlib import Path
from collections import Counter
def parse(text):
    p=text.rsplit('\\boxed',1)
    if len(p)!=2:return None
    m=re.match(r'\s*\{\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.0+)?)\s*\}',p[-1])
    if not m:return None
    return str(int(m[1].replace(',','').split('.')[0]))
def prepare():
    import pyarrow.parquet as pq
    rng=random.Random(26417)
    manifest=json.load(open('inputs/math/manifest.json'))
    assert manifest['split']=='train' and len(manifest['files'])==7
    pools={i:[] for i in range(1,6)}
    seen=set()
    for name,file in sorted(manifest['files'].items()):
        f=Path('inputs/math',name+'.parquet')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==file['sha256']
        for i,row in enumerate(pq.read_table(f).to_pylist()):
            q=row['problem'].strip()
            y=parse(row['solution'])
            if y is None or len(q)>650 or '[asy]' in q or q in seen:continue
            if row['level'] not in {f'Level {j}' for j in pools}:continue
            level=int(row['level'][-1])
            seen.add(q)
            pools[level].append(dict(id=f'{name}/{i}',level=level,q=q,y=y))
    for p in pools.values(): rng.shuffle(p)
    print('eligible',list(map(len,pools.values())))
    for split,n in [('calib',40),('pilot',40),('smoke',8)]:
        rows=[p.pop() for p in pools.values() for _ in range(n)]
        rng.shuffle(rows)
        f=Path('inputs',split+'.json')
        data=json.dumps(rows,ensure_ascii=False,indent=2).encode()
        if f.exists(): assert f.read_bytes()==data
        else:f.write_bytes(data)
        print(split,len(rows),Counter(r['level'] for r in rows),hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    assert parse(r'\boxed{3} \boxed{-16}')=='-16' and parse(r'\boxed{2/3}') is None
    assert parse(r'\boxed{1,234}')=='1234' and parse(r'\boxed{3.2}') is None
    prepare()
