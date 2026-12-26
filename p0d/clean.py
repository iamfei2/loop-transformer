"""Prospective replication with independent train rows and extra leakage screens."""
import re,sys,random,collections,hashlib
from p0d.common import R,DIES,get,save
from p0d.prepare import canonical,grams,prior,good
from p0d.source import SRC,REV,HASHES,file
from tokenizers import Tokenizer
import pyarrow.parquet as pq

S=R.parent/'p0d2'
arms=['hot-direct','hot-rewind','hot-tail']
def order2(d):
    seq=[(0,1,2),(1,0,2),(2,0,1),(2,1,0),(0,2,1),(1,2,0),(0,1,2),(1,0,2)]
    return [arms[i] for i in seq[d-8]]
def flagged(q):
    return bool(re.search(r'#|\b(?:ans(?:wer)?s?|results?|hints?|tips?|key|sol|solutions?)\b\s*(?:[.:=]|is\b|are\b)|\b(?:answer|answers)\b|American Invitational|[.](?:jpe?g|png)|\\(?:includegraphics|boxed)|\b(?:figure|diagram|image|picture|proof|example above|explanation)\b',q,re.I))
def literal(q,y):
    return bool(re.search(r'(?<!\d)'+re.escape(y.lstrip('-'))+r'(?!\d)',q.replace(',','')) or
                re.search(r'(?<!\d)'+re.escape(y.lstrip('-'))+r'(?!\d)',q))
def screen(q,y):
    return not flagged(q) and not literal(q,y)
def assemble():
    tp=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    pools=collections.defaultdict(list)
    for i in (0,2):
        assert hashlib.sha256(file(i).read_bytes()).hexdigest()==HASHES[i]
        offset=0
        for batch in pq.ParquetFile(file(i)).iter_batches(4096):
            for j,x in enumerate(batch.to_pylist()):
                name=x['source']
                if name not in ['cn_contest','olympiads'] or not good(x):continue
                q=x['problem'].strip();y=x['answer'];sol=x['solution']
                if not screen(q,y):continue
                if re.search(r'##|\.jpg|\.png|https?://',sol[-300:],re.I):continue
                if not re.search(r'(?<![0-9])'+re.escape(y)+r'(?![0-9])',sol[-130:]):continue
                pools[name].append((f'{i}/{offset+j}',q,y,x['problem_type']))
            offset+=batch.num_rows
    print({k:len(v) for k,v in pools.items()})
    old=get(R/'questions.json')
    ids={v['id'] for v in old}
    seen=set(canonical(q) for q in prior())|{canonical(v['q']) for v in old}
    postings=collections.defaultdict(list);sz=[]
    def add(g):
        for w in g:postings[w].append(len(sz))
        sz.append(len(g))
    for t in seen:add(grams(t))
    rng=random.Random(17500431)
    out=[[] for _ in DIES];gold={}
    for s in ['cn_contest','olympiads']:
        rng.shuffle(pools[s]);n=0
        for k,q,y,subject in pools[s]:
            if k in ids or canonical(q) in seen or len(tp.encode(q,add_special_tokens=False).ids)>256:continue
            g=grams(canonical(q))
            cnt=collections.Counter(j for w in g for j in postings.get(w,()))
            if any(4*v>=3*(len(g)+sz[j]-v) for j,v in cnt.items()):continue
            add(g);seen.add(canonical(q));gold[k]=y
            out[n%8].append(dict(id=k,q=q,domain=subject,source=s))
            n+=1
            if n==384:break
        assert n==384,n
    for part in out:rng.shuffle(part)
    qs=[dict(x,seed=16300000+10*i) for i,x in enumerate(v for group in zip(*out,strict=True) for v in group)]
    meta=dict(dataset=SRC,revision=REV,split='train',license='apache-2.0',
              sources={'cn_contest':384,'olympiads':384},file_hashes={file(i).name:HASHES[i] for i in (0,2)},
              row_ids='zero-indexed shard/row',pre_filter_counts={s:len(v) for s,v in pools.items()})
    return dict(questions=qs,answers=gold,manifest=meta)
if __name__=='__main__':
    for name,x in assemble().items():
        p=S/(name+'.json')
        if not p.exists() and '--write' in sys.argv:save(p,x)
        assert x==get(p)
        print(name,len(x),hashlib.sha256(p.read_bytes()).hexdigest())
