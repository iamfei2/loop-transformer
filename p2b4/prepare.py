"""Disjoint NuminaMath training panel. Keep source answers separate from model inputs."""
from p2b3.prepare import historical,F,DATA,questions,prev_b2,bank,REV,SRC,HASHES,file
from p2b3.core import questions as b3,checksum,get,save,Path,encode
from p0d.prepare import canonical,good
from p0f.prepare import keep
from p2b4.numeric import number
import pyarrow.parquet as pq
import re,hashlib,random
from collections import Counter,defaultdict
R=Path('runs/p2b4')
STATE=Path('.runtime/p2b4')
SEED=8541908
def history():
    return historical()+get(F/'questions.json')+sum([questions(n) for n in ('dev','confirm','train','valid')],[])+prev_b2('confirm')+b3('confirm')
def index():
    b=bank()
    for r in history()+get(DATA/'questions.json'):b.insert(r['q'],False)
    return b

def eligible(x):
    if x['synthetic'] or x['question_type']!='math-word-problem' or x['problem_is_valid']!='Yes' or x['solution_is_valid']!='Yes':return
    q=x['problem'].strip();y=x['answer'] or '';z=x['solution'] or ''
    v=number(y)
    if not v or not re.fullmatch(r'-?[0-9]{1,7}(?:/[0-9]{1,7})?',v):return
    if '/' not in v:
        if not good(x):return
    else:
        if not 60<=len(q)<=700 or q.count('?')>1 or len(canonical(q))<40:return
        if re.search(r'\\boxed|\\includegraphics|diagram|figure|image|as shown|(?:the|a) graph below|as above|proof|prove|show that|aime|amc\s*\d|multiple.choice|choose the correct|express.*(?:pair|list)|following (?:statements|questions)|\([aA]\).*\([bB]\)|\(1\).*\(2\)|\[\w+\.png|http|<img|[\u4e00-\u9fff]',q,re.I|re.S):return
        if not re.search(r'\b(?:find|what|determine|calculate|compute|evaluate|maximum|minimum|smallest|largest|least|greatest|probability)\b',q,re.I):return
        if re.search(r'\b(?:round(?:ed|ing)?\s+to|decimal places?|significant (?:figures?|digits?)|nearest|approximate(?:ly)?|as a percent(?:age)?)\b',q,re.I):return
        a,b=v.lstrip('-').split('/')
        qs=re.sub(r'\s+','',q)
        if any(w in qs for w in [a+'/'+b,'frac{'+a+'}{'+b+'}',y.lstrip('-')]):return
    if not keep(q,y) or re.search(r'##|\.jpg|\.png|https?://',z[-300:],re.I):return
    if not re.search(r'(?<![0-9])'+re.escape(y)+r'(?![0-9])',z[-160:]):return
    if re.search(r'(?:^|\s)1[.)]\s.*?(?:^|\s)2[.)]\s|\\text\{(?:answer|solution)|\b(?:Part [AB]|respectively find|find all)\b',q,re.S|re.I):return
    if max(len(encode(s,q)) for s in ('e2e','r1'))>256:return
    return q,v

def scan():
    old=history();ids={x['id'] for x in old}
    pools=defaultdict(list)
    for i in range(3):
        f=file(i)
        assert f.resolve()==Path.cwd()/f and checksum(f)==HASHES[i]
        off=0
        for batch in pq.ParquetFile(f).iter_batches(4096):
            for j,x in enumerate(batch.to_pylist()):
                src=x['source']
                if src not in ('cn_k12','cn_contest','olympiads','aops_forum','inequalities'):continue
                k=f'{i}/{off+j}'
                if k in ids:continue
                pair=eligible(x)
                if pair:
                    q,v=pair
                    pools['frac' if '/' in v else 'int',src].append((k,q,v))
            off+=batch.num_rows
        print(i,{str(k):len(p) for k,p in pools.items()})
    b=index();n=len(b.exact)
    pool={}
    for (kind,src),rows in sorted(pools.items(),reverse=True):
        random.Random(f'{SEED}-{kind}-{src}').shuffle(rows)
        pool[kind+'-'+src]=[r for r in rows if b.insert(r[1])]
        print(kind,src,len(pool[kind+'-'+src]))
    return dict(history=n,ids=len(ids),rows=pool)
if __name__=='__main__':
    p=STATE/'pool.json';value=scan()
    if not p.exists():save(p,value)
    assert get(p)['history']==value['history'] and get(p)['rows']=={k:[list(r) for r in v] for k,v in value['rows'].items()}
    print(checksum(p))
