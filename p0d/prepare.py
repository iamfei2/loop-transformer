"""Build disjoint competition training questions and retain source-row provenance."""
import re,random,sys,collections
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from p0d.source import REV,SRC,HASHES,file
from p0d.common import R,get,save,norm,hashlib,Path

def canonical(q):
    return re.sub('[^a-z0-9]','',norm(q))
def grams(s):
    return set(s[i:i+6] for i in range(max(0,len(s)-5)))

def prior():
    for f in Path('inputs/math').glob('*.parquet'):
        yield from pq.read_table(f,columns=['problem'])['problem'].to_pylist()
    for path in ['inputs/source.json','inputs/pilot.json','inputs/calib.json','inputs/smoke.json',
                 'runs/p0b/hard.json','runs/p0c/fresh.json','runs/p0c2/fresh.json']:
        for row in get(path):yield row.get('q',row.get('raw_question'))

def good(x):
    if x['synthetic'] or x['question_type']!='math-word-problem':return False
    if x['problem_is_valid']!='Yes' or x['solution_is_valid']!='Yes':return False
    y=x['answer'] or ''
    if not re.fullmatch(r'-?(?:0|[1-9][0-9]{0,6})',y) or str(int(y))!=y:return False
    q=x['problem'].strip()
    if not 60<=len(q)<=700 or q.count('?')>1 or len(canonical(q))<40:return False
    if re.search(r'\\boxed|\\includegraphics|diagram|figure|image|as shown|(?:the|a) graph below|as above|proof|prove|show that|aime|amc\s*\d|multiple.choice|choose the correct|express.*(?:pair|list)|following (?:statements|questions)|\([aA]\).*\([bB]\)|\(1\).*\(2\)|\[\w+\.png|http|<img|[\u4e00-\u9fff]',q,re.I|re.S):return False
    if not re.search(r'\b(?:find|what|determine|how many|calculate|compute|evaluate|number of|maximum|minimum|smallest|largest|least|greatest|remainder)\b',q,re.I):return False
    return re.search(r'(?<!\d)'+re.escape(y)+r'(?!\d)',(x['solution'] or '')[-240:]) is not None

def make():
    pools=collections.defaultdict(list)
    for i in (0,2):
        f=file(i)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==HASHES[i]
        offset=0
        for b in pq.ParquetFile(f).iter_batches(4096):
            for j,x in enumerate(b.to_pylist()):
                if x['source'] not in ('olympiads_ref','cn_contest','olympiads') or not good(x):continue
                pools[x['source']].append((f'{i}/{offset+j}',x['problem'].strip(),x['answer'],x['problem_type']))
            offset+=b.num_rows
    print('eligible', {s:len(xs) for s,xs in pools.items()})
    inventory=set(map(canonical,prior()))
    postings=collections.defaultdict(list)
    sizes=[]
    def add(g):
        for word in g:postings[word].append(len(sizes))
        sizes.append(len(g))
    for q in sorted(inventory):add(grams(q))
    tp=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    rng=random.Random(20261227);samples=[];labels={};reject=collections.Counter()
    for s,n in [('olympiads_ref',96),('cn_contest',336),('olympiads',336)]:
        rng.shuffle(pools[s]);got=0
        for key,q,y,subject in pools[s]:
            t=canonical(q)
            if t in inventory:reject['exact']+=1;continue
            g=grams(t);counts=collections.Counter(i for w in g for i in postings.get(w,()))
            if any(4*c>=3*(sizes[i]+len(g)-c) for i,c in counts.items()):reject['near']+=1;continue
            if len(tp.encode(q,add_special_tokens=False).ids)>256:reject['length']+=1;continue
            inventory.add(t);add(g)
            samples.append(dict(id=key,q=q,source=s,domain=subject))
            labels[key]=y;got+=1
            if got==n:break
        assert got==n,(got,n)
    by_die=[[] for _ in range(8)]
    for i,r in enumerate(samples):by_die[i%8].append(r)
    for xs in by_die:rng.shuffle(xs)
    chosen=[dict(x,seed=14800000+i*10) for i,x in enumerate(row for part in zip(*by_die,strict=True) for row in part)]
    assert len(labels)==len(chosen)==768
    manifest=dict(dataset=SRC,revision=REV,split='train',license='apache-2.0',file_hashes={file(i).name:HASHES[i] for i in (0,2)},
       row_ids='zero-indexed shard/row',pre_filter_counts={k:len(v) for k,v in pools.items()},rejections=dict(reject),
       sources=dict(collections.Counter(x['source'] for x in chosen)),domains=dict(collections.Counter(x['domain'] for x in chosen)))
    return dict(questions=chosen,answers=labels,manifest=manifest)

if __name__=='__main__':
    for name,content in make().items():
        p=R/(name+'.json')
        if not p.exists() and '--write' in sys.argv:save(p,content)
        assert get(p)==content
        print(name,len(content),hashlib.sha256(p.read_bytes()).hexdigest())
