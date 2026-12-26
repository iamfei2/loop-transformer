"""Preliminary audit and sample-budget upper bound. Does not estimate online speedup."""
import json,sys,time,random,statistics,subprocess
from collections import Counter,defaultdict
from pathlib import Path
from itertools import accumulate
from prepare import parse
root=Path('runs/pilot1')
def load(f):return json.loads(f.read_text())
def write(filename,data):
    f=root/filename
    t=f.with_suffix('.part')
    t.write_text(json.dumps(data,indent=2)+'\n')
    t.replace(f)
def measure():
    rows=defaultdict(list)
    matched=0
    for d in range(8,16):
        folder=root/str(d)
        cells={}
        for f in folder.glob('e2_*.json'):
            x=load(f)
            b,k,s=x['b'],x['k'],x['shared']
            assert b in (8,16,32,64,128) and k in (0,1,2,4,8) and (k or not s)
            assert x['die']==d and len(x['bg_end'])==len(x['before'])==b and min(x['before'])==8
            assert f.name==f'e2_{b}_{k}_{int(s)}.json'
            assert len(x['inj_end'])==(1 if s else k)
            assert all(0<t<=x['seconds'] for t in x['bg_end']+x['inj_end'])
            assert x['cached']==([128] if s else [0]*k)
            cells[b,k,s]=x
        for (b,k,s),x in cells.items():
            if not k or (b,0,False) not in cells:continue
            base=cells[b,0,False]
            same=base['before']==x['before']
            matched+=int(same)
            rows[f'{b}_{k}_{int(s)}'].append(dict(die=d,aligned=same,own_s=max(x['inj_end']),
                bg_tail_delta_s=max(x['bg_end'])-max(base['bg_end']),
                bg_sum_delta_s=sum(x['bg_end'])-sum(base['bg_end'])))
    full=len(rows)==40 and all(len(v)==8 for v in rows.values())
    return dict(complete=full,paired=sum(map(len,rows.values())),same_injection_state=matched,
                rows=rows,median_tail_delta_s={k:statistics.median(r['bg_tail_delta_s'] for r in v)
                for k,v in rows.items() if all(r['aligned'] for r in v)})
def correct_prefix(values,y):
    votes=Counter()
    out=[]
    for v in values:
        if v is not None:votes[v]+=1
        out.append(bool(votes and votes.most_common(1)[0][0]==y))
    return out
def summarize(split):
    inputs=load(Path('inputs',split+'.json'))
    rows=[]
    for d in range(8,16):
        expected=inputs[d-8::8]
        done=[]
        for f in sorted((root/str(d)).glob(split+'_*.json')):
            x=load(f)
            assert x['die']==d and x['n']==32 and not x['thinking']
            done.extend(x['records'])
        assert [a['id'] for a in done]==[a['id'] for a in expected]
        for a,q in zip(done,expected):
            assert [s['index'] for s in a['samples']]==list(range(32))
            for s in a['samples']:
                assert s['length']==len(s['tokens'])<=2048 and s['pred']==parse(s['text'])
                assert s['hit']==(s['pred']==q['y'])
            rows.append((q,a['samples']))
    stats=[]
    for seed in (1,2,3):
        rng=random.Random(seed)
        matched=[]
        for q,samples in rows:
            vs=[s['pred'] for s in samples]
            rng.shuffle(vs)
            matched.append(correct_prefix(vs,q['y']))
        # At least one sample per question. With hindsight, each recoverable
        # question costs the first prefix at which its plurality vote is correct.
        costs=sorted(row.index(True) for row in matched if any(row))
        for k in (1,2,4,8,16,32):
            stats.append(dict(permutation=seed,k=k,uniform=sum(row[k-1] for row in matched),
                sample_oracle=sum(c<=len(rows)*(k-1) for c in accumulate(costs))))
    return dict(questions=len(rows),any_correct=sum(any(s['hit'] for s in v) for q,v in rows),
          unparsed=sum(s['pred'] is None for q,v in rows for s in v),
          truncated=sum(s['finish']=='length' for q,v in rows for s in v),
          tokens=sum(s['length'] for q,v in rows for s in v),counts=stats)
if __name__=='__main__':
    assert correct_prefix([None,'7','8','8'],'8')==[False,False,False,True]
    assert correct_prefix(['2','1','1','2'],'2')==[True,True,False,True]
    subprocess.run(['sha256sum','-c','runs/pilot1.sha256'],check=True)
    while True:
        a=measure()
        print(time.strftime('%FT%T'),a['paired'],a['same_injection_state'])
        if a['complete']: write('costs.json',a)
        phases=[load(root/str(i)/'status.json')['phase'] for i in range(8,16)]
        if 'ERROR' in phases:sys.exit('worker failed')
        if phases==['COMPLETE']*8:
            assert a['complete']
            for name in ('calib','pilot'):
                write(name+'_summary.json',summarize(name))
            print('verified pilot samples and E2 records')
            break
        if '--watch' not in sys.argv:break
        time.sleep(45)
