"""Create six new blocks of training rows, each split across eight dies."""
import random,re,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from p0e.prepare import Bank,previous,E,good,file,HASHES,SRC,REV,screen,single
from p0e.sensitivity import PLURAL
from p0e.core import get,save,DIES
F=Path('runs/p0f')
SOURCES=['olympiads']*4+['aops_forum','cn_k12']
N=1536
def historical():
    return previous()+get(E/'questions.json')
def bank():
    b=Bank()
    for row in get(E/'questions.json'):b.insert(row['q'],False)
    return b
def keep(t,y):
    return (screen(t,y) and single(t) and not re.search(PLURAL,t) and
            not re.search(r'(?:\b(?:options?|choices?|ans|correct|translated|website|source|posted|replies|forum|thanks|removed|edit|contest problem)\b|@|[<>]img|(?:\(?A[.)]\s.*?\(?B[.)]\s)|\$\([A-E]\)\$|\\(?:url|href|begin\{array\})|_{3,}|\b[ab]\.\s.*?\bb\.\s|\b[ab]\)\s.*?\bb\)\s)',t,re.S|re.I))
def generate():
    tok=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    used={x['id'] for x in historical()}
    groups=defaultdict(list)
    for i in range(3):
        f=file(i)
        assert f.resolve()==Path.cwd()/f and hashlib.sha256(f.read_bytes()).hexdigest()==HASHES[i]
        pos=0
        for batch in pq.ParquetFile(f).iter_batches(4096):
            for j,x in enumerate(batch.to_pylist()):
                k=f'{i}/{pos+j}'
                if k in used or x['source'] not in SOURCES or not good(x):continue
                t=x['problem'].strip();y=x['answer'];s=x['solution']
                if not keep(t,y) or re.search(r'##|\.jpg|\.png|https?://',s[-300:],re.I):continue
                if not re.search(r'(?<![0-9])'+re.escape(y)+r'(?![0-9])',s[-130:]):continue
                if len(tok.encode(t,add_special_tokens=False).ids)>256:continue
                groups[x['source']].append((k,t,y,x['problem_type']))
            pos+=batch.num_rows
        print('train',i,{k:len(v) for k,v in groups.items()})
    b=bank()
    rng=random.Random(9283417)
    qs=[];g={}
    for name,nblock in Counter(SOURCES).items():
        rng.shuffle(groups[name])
        count=0
        for k,t,y,dom in groups[name]:
            if not b.insert(t):continue
            qs.append(dict(id=k,source=name,domain=dom,q=t,seed=30000000+100*len(qs)))
            g[k]=y; count+=1
            if count==N*nblock:break
        print('selected',name,count)
        assert count==N*nblock
    return dict(questions=qs,labels=g,manifest=dict(dataset=SRC,revision=REV,split='train',license='apache-2.0',
        row_ids='zero-based shard/row',source_sha256={file(i).name:HASHES[i] for i in range(3)},
        excluded_prior=len(used),sampling_seed=9283417,block_size=N,blocks=SOURCES,
        domains=dict(Counter(x['domain'] for x in qs)),sources=dict(Counter(x['source'] for x in qs))))
if __name__=='__main__':
    for name,z in generate().items():
        p=F/(name+'.json')
        if not p.exists() and '--write' in sys.argv:save(p,z)
        assert get(p)==z
        print(p,len(z),hashlib.sha256(p.read_bytes()).hexdigest())
