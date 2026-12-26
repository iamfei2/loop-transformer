import json,hashlib,random,re,unicodedata
from pathlib import Path
from prepare import parse
R=Path('runs/p0c')
DIES=tuple(range(8,16))
CUE='\n\nI must finish now. My best final answer, as an integer in a box, is '+r'\boxed{'
ARMS=('continue','restart','finish')
def get(p):return json.loads(Path(p).read_text())
def save(p,x):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s)).lower()
def inputs():
    import pyarrow.parquet as pq
    exclude=set()
    ids=set()
    for f in ['inputs/calib.json','inputs/pilot.json','inputs/smoke.json','runs/p0b/hard.json','inputs/source.json']:
        for z in get(f):
            exclude.add(norm(z.get('q',z.get('raw_question'))))
            ids.add(z.get('orig_id',z['id']))
    m=get('inputs/math/manifest.json')
    assert m['split']=='train'
    pool=[]
    for name,meta in sorted(m['files'].items()):
        p=Path('inputs/math',name+'.parquet')
        assert sha(p)==meta['sha256'] and '/train-' in meta['url']
        for i,row in enumerate(pq.read_table(p).to_pylist()):
            q=row['problem'].strip()
            y=parse(row['solution'])
            if row['level']!='Level 5' or norm(q) in exclude or f'{name}/{i}' in ids or name+str(i) in ids:continue
            if y is None or '[asy]' in q or len(q)>650 or row['solution'].count('\\boxed')!=1:continue
            if re.search('separated by commas|comma-separated',q,re.I):continue
            exclude.add(norm(q))
            pool.append(dict(id=f'{name}/{i}',q=q,y=y))
    selected=random.Random(613719).sample(pool,384)
    fresh=[dict(id=x['id'],q=x['q'],seed=9130000+i*10) for i,x in enumerate(selected)]
    dev=[]
    old={r['id']:r for f in Path('runs/p0b').glob('*/h?.json') for r in get(f)['records']}
    for row in get('runs/p0b/hard.json'):
        if row['id']=='precalculus/62':continue
        for s in old[row['id']]['samples']:
            if s['finish']=='length' and parse(s['text']) is None:
                assert len(s['tokens'])==2048
                dev.append(dict(**row,index=s['index'],seed=9230000+len(dev)*10))
                break
    assert len(dev)==85 and len(set(x['id'] for x in fresh+dev))==469
    return dict(fresh=fresh,dev=dev,labels={x['id']:x['y'] for x in selected},eligible=len(pool))
def inherited(d):
    selected={x['id']:x['index'] for x in get(R/'dev.json')[d-8::8]}
    return {r['id']:r['samples'][selected[r['id']]] for f in Path('runs/p0b').glob('*/h?.json')
            for r in get(f)['records'] if r['id'] in selected}
def template(q):
    return [dict(role='user',content=q+r' Solve the problem and present the final answer in \boxed{}.')]
def order(d):
    import itertools
    return list(itertools.permutations(ARMS))[(d-8)%6]
if __name__=='__main__':
    for key,x in inputs().items():
        p=R/(key+'.json')
        if p.exists():assert get(p)==x
        else:save(p,x)
        print(p,sha(p),len(x) if not isinstance(x,int) else x)
