"""Check train provenance, input strings, tokenization and eligibility offline."""
from collections import Counter
from p0e.core import *
from p0e.prepare import Bank,previous,targets,single,screen,SRC,REV,HASHES,file
from p0d.verify import initial_check,integer,check_hashes

def dataset():
    check_hashes(E/'initial.sha256')
    q=get(E/'questions.json');y=get(E/'answers.json');meta=get(E/'manifest.json')
    assert meta['split']=='train' and meta['dataset']==SRC and meta['revision']==REV
    assert meta['file_hashes']=={file(i).name:HASHES[i] for i in (0,2)}
    assert len(q)==len(y)==1536 and set(y)=={v['id'] for v in q}
    assert set(y).isdisjoint(x['id'] for x in previous())
    bank=Bank()
    for j,x in enumerate(q):
        assert set(x)=={'id','seed','q','domain','source'} and x['seed']==18800000+10*j
        t=x['q'];a=y[x['id']]
        assert str(int(a))==a and screen(t,a) and single(t) and bank.insert(t)
    assert meta['sources']==targets and meta['domains']==Counter(x['domain'] for x in q)
    for d in DIES:assert Counter(x['source'] for x in q[d-8::8])=={'cn_contest':48,'olympiads':144}
    print('PASS input IDs, train provenance, text/near duplicates and source balance')
    return q

def initial(q,d):
    qs=q[d-8::8];root=E/str(d)
    s=get(root/'initial-smoke.json')
    assert s['die']==d and integer(s['answer'])=='42'
    rows={};keys=[]
    for i in (0,1):
        a=get(root/f'initial{i}.json')
        assert a['die']==d and a['batch']==i and a['seconds']>0 and len(a['rows'])==96
        keys+=initial_check(a['rows'],qs[i*96:(i+1)*96])
        rows.update(a['rows'])
    assert 0<len(keys)<=144 and len(rows)==192
    return rows,keys

if __name__=='__main__':
    q=dataset()
    ns=[len(initial(q,d)[1]) for d in DIES]
    print('PASS 1536 initial token sequences, prompts, seeds and independent parser. Eligible',ns,sum(ns))
