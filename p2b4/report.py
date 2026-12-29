"""Revalidate on the source machine and rebuild every statistic from the redacted archive."""
import sys
from concurrent.futures import ProcessPoolExecutor
from p2b4.core import *
from p2b4.stats import summarize,differences
from p2b4.gate import guard,complete,check_hashes
from p2b4.audit import replay
from p0f.analysis import unpack,compress
from p0f.archive import resource_stats

FILES=['gate.json','gate.sha','confirm-e2e.json.gz','confirm-r1.json.gz','confirm.json','confirm.md']
def files():return [R/x for x in FILES]

def project(s,data):
    meta=get(R/'manifest.json')['splits']['confirm']
    refs=meta['order'];n=len(refs)
    assert n==meta['n'] and len(set(k for k,_,_ in refs))==n
    stats=[];rows=[]
    jobs=[(s,w,d) for w in range(3) for d in DIES]
    for (stage,w,d),p in zip(jobs,data['packs'],strict=True):
        assert (s,w,d)==(p['stage'],p['seed'],p['die'])
        expected=refs[(d-8+3*w)%8::8]
        chunks=[expected[j::(n//192)] for j in range(n//192)]
        assert len(p['rows'])==len(expected)
        assert len(p['stats'])==len(chunks)*len(ARMS)
        assert set(p['hashes'])=={'complete.json'}|{f'{j}-{a}.json' for j in range(len(chunks)) for a in ARMS}
        for j,items in enumerate(chunks):
            part=p['rows'][j*24:(j+1)*24]
            assert len(part)==len(items)==24
            for row,(k,src,digest) in zip(part,items,strict=True):
                assert (row['id'],row['source'],row['seed'],row['cohort'])==(k,src,w,8*j+(d-8+3*w)%8)
                assert set(row['arms'])==set(ARMS) and row['kind'] in ('frac','int')
            for idx,a in enumerate(order(ARMS,w,d,j)):
                c=p['stats'][len(ARMS)*j+idx]
                assert [c['arm'],c['chunk'],c['n']]==[a,j,24]
                xs=[r['arms'][a] for r in part]
                assert c['charged']==sum(x['tokens'] for x in xs)
                assert c['requests']==sum(1+sum(q[4] for q in x['marks']) for x in xs)
                assert c['events']==sum(len(x['events']) for x in xs)
                assert 0<c['encoded']<=c['cut']<=c['seconds'] and sum(c['counts'].values())==c['requests']
                assert 0<=c['cached']<=c['prompt'] and 0<=c['cancelled']<=c['charged']
                assert c['overrun']==max(0,c['seconds']-LIMIT)
                for x in xs:assert [q[0] for q in x['marks']]==c['marks'][:len(x['marks'])]
        stats.extend(p['stats']);rows.extend(p['rows'])
    assert len(rows)==3*n and len(stats)==3*n//24*len(ARMS)
    for w in range(3):
        for src,nt in meta['sources'].items():
            for kind in ('int','frac'):
                assert sum(r['source']==src and r['kind']==kind and r['seed']==w for r in rows)==nt//2
    assert len({(r['id'],r['kind']) for r in rows})==n
    usage={a:{k:sum(c[k] for c in stats if c['arm']==a) for k in
              ('charged','requests','seconds','events','encoded','prompt','cached','cancelled','overrun')} for a in ARMS}
    hw=resource_stats(data['samples'])
    assert hw['phases']['timed']['samples']>0
    assert all(data['window']['start']<=x['time']<=data['window']['end'] for x in data['samples'])
    results,qs=summarize(rows)
    return dict(questions=n,runs=len(rows),batches=len(stats),usage=usage,resources=hw,window=data['window'],
                die_hours=sum(c['seconds'] for c in stats)/3600,results=results),qs

def document(table):
    from p2b4.render import markdown
    return markdown(table)

def both(panels,table):
    first=all(all(table[s]['results']['gates']['all'].values()) for s in MODELS)
    second=all(all(table[s]['results']['gates']['frac'].values()) for s in MODELS)
    return dict(models=table,interaction=differences(panels),primary_pass=first,noninteger_pass=first and second)

def archive():
    guard();assert all(complete(s,'confirm') for s in MODELS)
    panels={};table={}
    for s in MODELS:
        jobs=[(s,w,d) for w in range(3) for d in DIES]
        with ProcessPoolExecutor(max_workers=4) as pool:
            packs=[]
            for p in pool.map(replay,jobs):
                print('Revalidated',s,p['seed'],p['die'],len(p['stats']),flush=True)
                packs.append(p)
        window=get(RAW/'confirm'/s/'window.json')
        samples=[json.loads(x) for x in (R/'devices.jsonl').read_text().splitlines() if x.strip()]
        data=dict(packs=packs,window=window,samples=[x for x in samples if window['start']<=x['time']<=window['end']])
        table[s],panels[s]=project(s,data)
        path=R/f'confirm-{s}.json.gz'
        if not path.exists():compress(path,data)
        assert unpack(path)==data
        del data,packs
    result=both(panels,table)
    p=R/'confirm.json'
    if not p.exists():save(p,result)
    assert result==get(p)
    md=R/'confirm.md'
    if not md.exists():md.write_text(document(result))
    assert md.read_text()==document(result)
    digest=''.join(checksum(p)+'  '+str(p)+'\n' for p in files())
    f=R/'confirm.sha256'
    if not f.exists():f.write_text(digest)
    assert f.read_text()==digest

def verify():
    check_hashes(R/'confirm.sha256')
    assert (R/'confirm.sha256').read_text()==''.join(checksum(p)+'  '+str(p)+'\n' for p in files())
    assert verified(R/'gate.json')
    panels={};table={}
    for s in MODELS:
        table[s],panels[s]=project(s,unpack(R/f'confirm-{s}.json.gz'))
    result=both(panels,table)
    assert result==get(R/'confirm.json')
    assert document(result)==(R/'confirm.md').read_text()
    print('VERIFIED P2-B4', {s:t['batches'] for s,t in table.items()})

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('export','verify')
    check_hashes(R/'frozen.sha256')
    check_hashes(R/'calibration.sha256')
    if mode=='export':archive()
    verify()
