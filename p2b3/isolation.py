"""Second check against every historical prompt and each earlier new prompt, no answers."""
from p2b3.prepare import historical,F,DATA,STATE as LOCAL,R,N,get,checksum,questions,prev_b2
SPLITS={'confirm':sum(N.values())}
from p0d.prepare import prior,canonical
from collections import Counter,defaultdict
import hashlib

def verify():
    past=historical()+get(F/'questions.json')
    for part in ('dev','confirm','train','valid'):past+=questions(part)
    past+=prev_b2("confirm")
    ids={x['id'] for x in past}
    seen=set()
    postings=defaultdict(list)
    sizes=[]
    def visit(t,new):
        q=canonical(t)
        if new:assert q not in seen
        if q in seen:return
        grams={q[i:i+6] for i in range(len(q)-5)}
        index=len(sizes)
        if new:
            common=Counter(i for g in grams for i in postings.get(g,()) if 3*len(grams)<=4*sizes[i] and 3*sizes[i]<=4*len(grams))
            assert all(c/(sizes[i]+len(grams)-c)<.75 for i,c in common.items())
        sizes.append(len(grams));seen.add(q)
        for g in grams:postings[g].append(index)
    for q in prior():visit(q,False)
    for x in past+get(DATA/'questions.json'):visit(x['q'],False)
    m=get(R/'manifest.json')
    assert len(seen)==m['historical_prompts']
    print('History',len(seen))
    for name,n in SPLITS.items():
        info=m['splits'][name]
        p=LOCAL/f'{name}-questions.json'
        assert checksum(p)==info['sha256']['questions']
        rows=get(p)
        assert len(rows)==info['n']==n
        for x,(k,source,digest) in zip(rows,info['order'],strict=True):
            assert x['id']==k and k not in ids and source==x['source']
            assert hashlib.sha256(x['q'].encode()).hexdigest()==digest
            ids.add(k)
            visit(x['q'],True)
        assert Counter(r['source'] for r in rows)==info['sources']
        print('PASS',name,n)
if __name__=='__main__':verify()
