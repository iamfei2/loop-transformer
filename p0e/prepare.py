"""P0-E disjoint subset of competition train. Source solution is only used here."""
from p0d.clean import screen,S
from p0d.prepare import prior,good,grams,canonical
from p0d.source import HASHES,SRC,REV,file
from p0d.common import get,save,R,DIES
from collections import Counter,defaultdict
from tokenizers import Tokenizer
import hashlib,random,re,sys
from pathlib import Path
import pyarrow.parquet as pq

E=Path('runs/p0e')
targets={'cn_contest':384,'olympiads':1152}
def single(t):
    return not re.search(
        r'(?<!\w)\(?a\).*?(?<!\w)\(?b\)|(?<!\w)\(i\).*?(?<!\w)\(ii\)|\?.+?\?|'
        r'\b(?:minimum|maximum|smallest|largest)\b.*?\band\s+(?:the\s+)?(?:minimum|maximum|smallest|largest)\b|'
        r'\b(?:find|determine|calculate|list|give)\s+(?:all\b|(?:the\s+)?(?:possible\s+)?values\b)|'
        r'\b(?:solution|translation|translated|solutions|remarks?|hint|explanation|shortlist|references?)\b|'
        r'(?<!\w)[bB]\)|_{4,}|-{4,}|(?:[a-z]+\.)+(?:com|net|org)\b|[①②③④]|\\begin\{(?:tabular|enumerate)\}',
        t,re.I|re.S)
def previous():
    return [x for p in [R,S] for x in get(p/'questions.json')]
class Bank:
    def __init__(self):
        self.postings=defaultdict(list); self.sizes=[]; self.exact=set()
        for t in prior():self.insert(t,False)
        for x in previous():self.insert(x['q'],False)
    def insert(self,t,check=True):
        z=canonical(t)
        if z in self.exact:return False
        gs=grams(z)
        if check:
            c=Counter(i for g in gs for i in self.postings.get(g,()))
            if any(4*v>=3*(self.sizes[i]+len(gs)-v) for i,v in c.items()):return False
        for g in gs:self.postings[g].append(len(self.sizes))
        self.sizes.append(len(gs));self.exact.add(z)
        return True
def assemble():
    tok=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    pool=defaultdict(list)
    used={x['id'] for x in previous()}
    for i in (0,2):
        assert hashlib.sha256(file(i).read_bytes()).hexdigest()==HASHES[i]
        offset=0
        for batch in pq.ParquetFile(file(i)).iter_batches(4096):
            for j,x in enumerate(batch.to_pylist()):
                key=f'{i}/{offset+j}'
                if x['source'] not in targets or key in used or not good(x):continue
                t=x['problem'].strip();y=x['answer'];sol=x['solution']
                if not screen(t,y) or not single(t):continue
                if re.search(r'##|\.jpg|\.png|https?://',sol[-300:],re.I):continue
                if not re.search(r'(?<![0-9])'+re.escape(y)+r'(?![0-9])',sol[-130:]):continue
                pool[x['source']].append((key,t,y,x['problem_type']))
            offset+=batch.num_rows
    print({k:len(v) for k,v in pool.items()})
    rng=random.Random(702610);bank=Bank(); out=[[] for _ in DIES];gold={}
    for source,n in targets.items():
        rng.shuffle(pool[source]);count=0
        for k,t,y,domain in pool[source]:
            if len(tok.encode(t,add_special_tokens=False).ids)>256 or not bank.insert(t):continue
            gold[k]=y
            out[count%8].append(dict(id=k,q=t,domain=domain,source=source))
            count+=1
            if count==n:break
        assert count==n,(source,count)
    for rows in out:rng.shuffle(rows)
    qs=[dict(x,seed=18800000+j*10) for j,x in enumerate(x for group in zip(*out,strict=True) for x in group)]
    return dict(questions=qs,answers=gold,manifest=dict(dataset=SRC,revision=REV,split='train',license='apache-2.0',
        sources=targets,seed=702610,domains=dict(Counter(x['domain'] for x in qs)),row_ids='zero-based shard/row',
        file_hashes={file(i).name:HASHES[i] for i in (0,2)},previous_rows=len(used)))
if __name__=='__main__':
    for name,x in assemble().items():
        p=E/(name+'.json')
        if '--write' in sys.argv and not p.exists():save(p,x)
        assert get(p)==x
        print(name,len(x),hashlib.sha256(p.read_bytes()).hexdigest())
