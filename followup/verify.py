"""Read-only P0-B audit, independent grading of scalar labels and budget arithmetic."""
import collections,hashlib,itertools,json,math,re,statistics,sys
from pathlib import Path

R=Path('runs/p0b')
def read(f):return json.loads(Path(f).read_bytes())
def check_hashes(list_file):
    n=0
    for line in list_file.read_text().splitlines():
        sig,filename=line.split('  ',1)
        f=Path(filename)
        assert f.resolve()==Path.cwd()/f and not f.is_absolute()
        assert hashlib.sha256(f.read_bytes()).hexdigest()==sig,filename
        n+=1
    return n
def audit_cost():
    s=read(R/'cost-summary.json')
    schedule=read(R/'schedule.json')
    counts=collections.Counter()
    pairs=[]
    for d in range(8,16):
        files=sorted((R/str(d)).glob('c???.json'))
        assert len(files)==78
        for j in range(0,78,6):
            block=[]
            for n in range(j,j+6):
                x=read(files[n])
                assert all(x[k]==v for k,v in schedule[str(d)][n].items())
                assert files[n].stem==f'c{n:03d}' and x['die']==d
                assert len(x['bg_end'])==x['b'] and 0<max(x['bg_end'])<=x['seconds']<=x['total']
                assert len(x['cached'])==len(x['inj_end'])==(1 if x['group'] else x['k'])
                if x['length']==64:assert not any(x['cached'])
                counts[x['length'],x['k']]+=1
                block.append(x)
            assert len({tuple(x['before']) for x in block})==1
            if block[0]['length']==64:
                base=statistics.mean(max(z['bg_end']) for z in block[::5])
                for v in block[1:5]:
                    pairs.append((d//2,v['b'],v['k'],(max(v['bg_end'])-base)*1e3))
    assert len(pairs)==320 and sum(counts.values())==624
    for name,index in [('joint',(1,2)),('action',(2,)),('load',(1,))]:
        errs=[]
        for board in range(4,8):
            train=collections.defaultdict(list)
            key=lambda x:tuple(x[i] for i in index)
            for p in pairs:
                if p[0]!=board:train[key(p)].append(p[3])
            errs.append(statistics.mean(abs(p[3]-statistics.median(train[key(p)])) for p in pairs if p[0]==board))
        expected=s['short_leave_board']['spill'][name]
        assert max(abs(x-y) for x,y in zip(errs,expected['by_holdout_ms'],strict=True))<1e-7
        assert abs(statistics.mean(errs)-expected['mae_ms'])<1e-7
    print('PASS: 624 cost cells, 320 paired short injections; board holdouts reproduced')

def scalar(text):
    if '\\boxed' not in text:return None
    m=re.match(r'\s*\{([^{}]+)\}',text.rpartition('\\boxed')[2])
    if not m:return None
    n=m[1].strip()
    if not re.fullmatch(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.0+)?',n):return None
    return str(int(n.split('.')[0].replace(',','')))

def winner(tape):
    choices=[p for p,n in tape if p is not None]
    if not choices:return None
    return max(choices,key=choices.count)

def traces():
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tok=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    tables={p.stem:pq.read_table(p).to_pylist() for p in Path('inputs/math').glob('*.parquet')}
    excluded={q['q'].strip() for name in ('pilot','smoke','calib') for q in read(f'inputs/{name}.json')}
    excluded|={q['raw_question'].strip() for q in read('inputs/source.json')}
    questions=read(R/'hard.json')
    keys=read(R/'answers.json')
    labels={}
    for q,y in zip(questions,keys,strict=True):
        assert q['id']==y['id'] and q['q'] not in excluded and q['id'] not in labels
        src,idx=q['id'].split('/')
        ref=tables[src][int(idx)]
        assert q['q']==ref['problem'].strip() and ref['level']==f"Level {y['level']}"
        assert scalar(ref['solution'])==y['y']
        labels[q['id']]=y['y']
    assert len(labels)==256
    data={};n=0;utf=0;finishes=collections.Counter()
    for d in range(8,16):
        assert read(R/str(d)/'status.json')['phase']=='COMPLETE'
        for b in range(4):
            f=read(R/str(d)/f'h{b}.json')
            assert f['die']==d and len(f['records'])==8
            for j,r in enumerate(f['records']):
                assert r['id']==questions[(b*8+j)*8+d-8]['id']
                tape=[]
                assert len(r['samples'])==8
                for index,s in enumerate(r['samples']):
                    n+=1
                    decoded=tok.decode(s['tokens'])
                    if decoded!=s['text']:
                        assert s['finish']=='length' and decoded.endswith('�') and decoded.rstrip('�').rstrip()==s['text'].rstrip(),(r['id'],decoded[-30:],s['text'][-30:])
                        utf+=1
                    assert scalar(decoded)==scalar(s['text'])
                    assert s['index']==index and len(s['tokens'])==s['length']
                    if s['finish']=='length':assert s['length']==2048
                    finishes[s['finish']]+=1
                    tape.append((scalar(decoded),len(s['tokens'])))
                data[r['id']]=tape
    assert n==2048 and set(labels)==set(data)
    print('PASS: train IDs, text and token replay',n,'partial UTF-8 suffixes',utf,dict(finishes))
    return labels,data

def verify_replay():
    labels,data=traces()
    ids=[i for i in labels if i!='precalculus/62']
    assert len(ids)==255
    for k in (2,4):
        replay=read(R/'hard-replay.json')[str(k)]
        capped=read(R/'hard-tokens.json')[str(k)]
        assert replay['ids']==capped['ids']==ids
        costs=[]
        for i in ids:
            for m in range(1,9):
                if winner(data[i][:m])==labels[i]:
                    costs.append(m-1)
                    break
        bound=sum(c<=(k-1)*len(ids) for c in itertools.accumulate(sorted(costs)))
        assert bound==replay['oracle']
        for limit,report in [(False,replay),(True,capped)]:
            for name,metric in report['metrics'].items():
                counts=metric['counts'] if limit else replay['counts'][name]
                assert len(counts)==255 and 1<=min(counts)<=max(counts)<=8
                if name=='uniform':assert set(counts)=={k}
                hits=[int(winner(data[i][:m])==labels[i]) for i,m in zip(ids,counts)]
                assert hits==(metric['hits'] if limit else replay['hits'][name])
                baseline=[winner(data[i][:k])==labels[i] for i in ids]
                assert metric['vs_uniform']['w']==sum(a and not b for a,b in zip(hits,baseline))
                assert metric['vs_uniform']['l']==sum(b and not a for a,b in zip(hits,baseline))
                assert sum(hits)==metric['correct'] and sum(counts)==metric['generated']
                used=sum(l for i,m in zip(ids,counts) for _,l in data[i][:m])
                if limit:
                    assert metric['tokens']==used+metric['unfinished_tokens']<=capped['cap']
                    assert capped['cap']==replay['metrics']['uniform']['tokens']
                else:
                    assert metric['tokens']==used and sum(hits)<=bound
                    if name!='retry_stop':assert sum(counts)==k*len(ids)
    print('PASS: prefix plurality, oracle, outcomes, token accounting for 8 policies x 2 budgets x 2 regimes')
if __name__=='__main__':
    for f in [Path('runs/pilot1.sha256'),R/'frozen.sha256',R/'analysis.sha256',R/'extra.sha256']:
        print(f,check_hashes(f))
    audit_cost()
    if '--cost' not in sys.argv:verify_replay()
    if (R/'SHA256SUMS').exists():print('artifact hashes',check_hashes(R/'SHA256SUMS'))
