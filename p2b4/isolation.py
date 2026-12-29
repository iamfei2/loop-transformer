"""Rebuild a length-pruned six-character index independently from all historical questions."""
from p2b4.prepare import history,R,STATE,get,checksum,DATA
from p0d.prepare import prior,canonical
from collections import Counter,defaultdict
import hashlib

def verify():
    hist=history()
    ids={x['id'] for x in hist}
    seen=set();lookup=defaultdict(list);sizes=[]
    def add(text,fresh=False):
        z=canonical(text)
        if fresh:assert z not in seen
        if z in seen:return
        g={z[i:i+6] for i in range(len(z)-5)}
        if fresh:
            hits=Counter(k for word in g for k in lookup.get(word,()) if 3*len(g)<=4*sizes[k] and 3*sizes[k]<=4*len(g))
            assert all(4*n<3*(len(g)+sizes[k]-n) for k,n in hits.items())
        for w in g:lookup[w].append(len(sizes))
        sizes.append(len(g));seen.add(z)
    for t in prior():add(t)
    for x in hist+get(DATA/'questions.json'):add(x['q'])
    m=get(R/'manifest.json')
    assert len(seen)==m['historical_prompts'] and len(ids)==m['historical_ids']
    print('history',len(seen),len(ids))
    for part,n in [('calib',960),('confirm',1920)]:
        h=m['splits'][part]
        f=STATE/f'{part}-questions.json'
        assert checksum(f)==h['sha256']['questions'] and checksum(STATE/f'{part}-labels.json')==h['sha256']['labels']
        q=get(f)
        assert len(q)==h['n']==n
        for x,(k,s,digest) in zip(q,h['order'],strict=True):
            assert set(x)=={'id','q'} and x['id']==k and k not in ids
            assert digest==hashlib.sha256(x['q'].encode()).hexdigest()
            ids.add(k);add(x['q'],True)
        print('PASS',part,n)
if __name__=='__main__':verify()
