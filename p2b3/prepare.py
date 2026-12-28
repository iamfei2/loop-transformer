"""New NuminaMath training rows disjoint from the P2 and P2-B2 panels."""
from p2.prepare import candidates,bank,historical,F,DATA,LOCAL,HASHES,SRC,REV,file
from p2.core import R as PREV,questions,save,get,checksum,Path
from collections import Counter
import hashlib,random,re
from p2b2.core import questions as prev_b2
R=Path('runs/p2b3')
STATE=Path('.runtime/p2b3')
N={'cn_contest':80,'inequalities':80,'cn_k12':800}
SEED=2938401
def build():
    pool=candidates()
    b=bank()
    for path in (F/'questions.json',DATA/'questions.json'):
        for x in get(path):b.insert(x['q'],False)
    prior=historical()+get(F/'questions.json')
    for name in ('dev','confirm','train','valid'):
        for x in questions(name):
            prior.append(x)
            b.insert(x['q'],False)
    for x in prev_b2('confirm'):
        prior.append(x);b.insert(x['q'],False)
    old={x['id'] for x in prior}
    excluded=len(b.exact)
    rng=random.Random(SEED)
    rows=[];labels={};rejected=Counter()
    for src,n in N.items():
        rng.shuffle(pool[src])
        actual=0
        for k,t,y,domain in pool[src]:
            if k in old or re.search(r'(?:^|\s)1[.)]\s.*?(?:^|\s)2[.)]\s|\\text\{(?:answer|solution)|\b(?:Part [AB]|respectively find|find all)\b',t,re.S|re.I) or not b.insert(t):
                rejected[src]+=1
                continue
            assert k not in labels
            rows.append(dict(id=k,q=t,source=src,domain=domain))
            labels[k]=y
            actual+=1
            if actual==n:break
        print(src,actual,n)
        assert actual==n
    rng.shuffle(rows)
    assert len(labels)==len(rows)==sum(N.values()) and not old.intersection(labels)
    def record(p,v):
        if not p.exists():save(p,v)
        assert get(p)==v
        return checksum(p)
    meta=dict(dataset=SRC,revision=REV,partition='train',seed=SEED,excluded_ids=len(old),
        historical_prompts=excluded,source_sha={file(i).name:HASHES[i] for i in range(3)},rejected=dict(rejected),
        splits=dict(confirm=dict(n=len(rows),sources=N,
            sha256={k:record(STATE/f'confirm-{k}.json',v) for k,v in [('questions',rows),('labels',labels)]},
            order=[[x['id'],x['source'],hashlib.sha256(x['q'].encode()).hexdigest()] for x in rows])))
    print('manifest',record(R/'manifest.json',meta))
if __name__=='__main__':build()
