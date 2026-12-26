"""Independent input, raw token and intervention checks. Read-only, CPU only."""
from pathlib import Path
import hashlib,json,math,re,statistics
from collections import Counter
from tokenizers import Tokenizer
from followup.verify import check_hashes,scalar
from p0c.core import R,get,DIES,inputs

def decoded(tp,ids):
    return tp.decode(ids,skip_special_tokens=True)
def gold_audit():
    import pyarrow.parquet as pq
    labels=get(R/'labels.json')
    files={f.stem:pq.read_table(f).to_pylist() for f in Path('inputs/math').glob('*.parquet')}
    for row in get(R/'fresh.json'):
        f,i=row['id'].split('/')
        raw=files[f][int(i)]
        assert raw['level']=='Level 5' and raw['problem'].strip()==row['q']
        assert raw['solution'].count(chr(92)+'boxed')==1
        assert scalar(raw['solution'])==labels[row['id']] is not None
    print('PASS raw train questions and independent gold extraction')

def hybrid_audit(tp, prior, hint, f, cont, extra, y):
    gen=f['tokens'][:64-len(hint)]
    cost=len(hint)+len(gen)
    cand=scalar(decoded(tp,prior+hint+gen))
    p=None
    for i in range(1,len(gen)+1):
        first=scalar(decoded(tp,hint+gen[:i]))
        if first is not None:
            if first==cand:
                p=math.exp(sum(f['logp'][:i])/i)
            break
    assert (p is None and extra['confidence'] is None) or abs(p-extra['confidence'])<1e-9
    resume=cont['tokens'][:2048-cost]
    final=scalar(decoded(tp,prior+resume))
    if final is None:final=cand
    for name in ('candidate','gate','fallback'):
        stop=name=='candidate' or (name=='gate' and p is not None and p>=.8)
        pred=cand if stop else final
        assert extra[name]['used']==(cost if stop else cost+len(resume))
        assert extra[name]['pred']==pred and extra[name]['hit']==int(pred==y)

def online(raw_only=False):
    gold_audit()
    check_hashes(R/'frozen.sha256')
    for label,rows in inputs().items():assert rows==get(R/(label+'.json'))
    tp=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
    cue=tp.encode('\n\nI must finish now. My best final answer, as an integer in a box, is \\boxed{',add_special_tokens=False).ids
    assert len(cue)==22
    gold=get(R/'labels.json')
    gold.update({r['id']:r['y'] for r in get('runs/p0b/answers.json')})
    previous={r['id']:r['samples'] for f in Path('runs/p0b').glob('*/h?.json') for r in get(f)['records']}
    result={} if raw_only else get(R/'scored.json')
    def score(key,ids,limit,gen,spent,sub,cut):
        pred=scalar(decoded(tp,ids+gen[:limit]))
        if not raw_only:
            assert sub['pred']==pred and sub['hit']==int(pred==gold[key])
            assert sub['used']==spent+min(len(gen),limit)
            assert sub['cut']==(cut or len(gen)>limit)
        return pred
    counts=Counter();utf=0
    for d in DIES:
        folder=R/str(d)
        s=get(folder/'smoke.json')
        assert s['die']==d and scalar(s['text'])=='42' and s['cue']==cue
        time_rows=get(folder/'timing.json')
        assert [x['k'] for x in time_rows]==[0,8,0]
        for x in time_rows:
            assert x['counts']==[512]*32+[384]*x['k']
            assert x['before']==[64]*32 and len(x['extra'])==x['k']
            assert len(x['bg'])==32 and all(0<t<x['seconds'] for t in x['bg']+x['extra'])
        new=get(R/'fresh.json')[d-8::8]
        dev=get(R/'dev.json')[d-8::8]
        old={r['id']:previous[r['id']][r['index']] for r in dev}
        ready=set()
        for arm in ('initial','early','continue','restart','finish'):
            file=folder/(arm+'.json')
            if not file.exists() and raw_only:continue
            batch=get(file)
            assert batch['arm']==arm and batch['die']==d
            if arm=='initial':
                initial=batch['rows']
                history={**initial,**old}
                expected=[x['id'] for x in new]
            elif arm=='early':
                expected=[q for q,v in initial.items() if len(v['tokens'])>1792 and scalar(decoded(tp,v['tokens'][:1792])) is None]
            else:
                expected=[q for q,v in history.items() if v['finish']=='length' and scalar(decoded(tp,v['tokens'])) is None]
                ready.update(expected)
            assert list(batch['rows'])==expected
            for item in new+dev:
                q=item['id']
                if q not in batch['rows']:continue
                v=batch['rows'][q]
                msg='<|im_start|>user\n'+item['q']+' Solve the problem and present the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                base=tp.encode(msg,add_special_tokens=False).ids
                assert base==s['prompt_ids'][q]
                hint=cue if arm in ('early','finish') else []
                prefix=history[q]['tokens'][:1792] if arm=='early' else history[q]['tokens'] if arm in ('continue','finish') else []
                prompt=base+prefix+hint
                assert v['prompt']==len(prompt) and v['prompt_sha']==hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                assert v['seed']==item['seed']+(arm!='initial')
                assert v['limit']==(256 if arm=='early' else 2048)-len(hint)
                gen=v['tokens']
                assert 0<len(gen)==len(v['logp'])<=v['limit']
                assert all(math.isfinite(a) and a<=1.e-4 for a in v['logp'])
                assert v['finish'] in ('stop','length') and (v['finish']=='stop' or len(gen)==v['limit'])
                text=decoded(tp,gen)
                if text!=v['text']:
                    assert v['finish']=='length' and text.endswith('�') and text.rstrip('�').rstrip()==v['text'].rstrip()
                    utf+=1
                counts[arm]+=1
                if not raw_only:
                    z=result[q]
                    assert z['die']==d and z['y']==gold[q]
                    if arm in ('early','initial'):
                        score(q,prefix+hint,v['limit'],gen,len(prefix+hint),z['early' if arm=='early' else 'base'],v['finish']=='length')
                    else:
                        for budget in [256,512,1024,2048]:
                            score(q,prefix+hint,budget-len(hint),gen,len(hint),z['actions'][str(budget)][arm],v['finish']=='length')
        if not raw_only:
            assert get(folder/'status.json')['phase']=='COMPLETE'
            fin=get(folder/'finish.json')['rows']
            con=get(folder/'continue.json')['rows']
            for q in ready:
                hybrid_audit(tp,history[q]['tokens'],cue,fin[q],con[q],result[q]['extra'],gold[q])
            for q in history:
                assert (q in ready)==('actions' in result[q])
    print('raw output audit',dict(counts),'UTF-8 tail exceptions',utf)
    if raw_only:return
    assert len(result)==469 and counts['initial']==384
    a=get(R/'summary.json')
    ns=[v for v in result.values() if v['split']=='fresh']
    assert len(ns)==384 and sum(x['base']['hit'] for x in ns)==a['initial']['correct']
    assert sum(x.get('early',x['base'])['hit'] for x in ns)==a['early']['all']['correct']
    for split in ('fresh','dev'):
        sub=[r for r in result.values() if 'actions' in r and r['split']==split]
        assert len(sub)==a[split]['n']
        for b in [256,512,1024,2048]:
            out=a[split]['budget'][str(b)]
            for arm in ('continue','restart','finish'):
                cells=[v['actions'][str(b)][arm] for v in sub]
                assert out['arms'][arm]['correct']==sum(v['hit'] for v in cells)
                assert out['arms'][arm]['parsed']==sum(v['pred'] is not None for v in cells)
                assert out['arms'][arm]['used']==sum(v['used'] for v in cells)
                assert out['arms'][arm]['strict']==sum(v['hit'] and not v['cut'] for v in cells)
                assert out['arms'][arm]['cut']==sum(v['cut'] for v in cells)
                if arm!='restart':
                    cmp=out['vs_restart'][arm]
                    diff=[r['actions'][str(b)][arm]['hit']-r['actions'][str(b)]['restart']['hit'] for r in sub]
                    assert (cmp['w'],cmp['l'],cmp['t'])==(diff.count(1),diff.count(-1),diff.count(0))
                    n=sum(map(abs,diff))
                    p=min(1,sum(math.comb(n,i) for i in range(min(cmp['w'],cmp['l'])+1))/2**n*2)
                    assert abs(p-cmp['exact_p'])<1e-12
        for arm in ('gate','fallback'):
            assert all(x['extra'][arm]['used']<=2048 for x in sub)
    import numpy as np
    for split in ('fresh','dev'):
        rows=[r for r in result.values() if 'actions' in r and r['split']==split]
        diff=np.array([r['actions']['2048']['continue']['hit']-r['actions']['2048']['restart']['hit'] for r in rows])
        sample=np.random.default_rng(24813).integers(len(diff),size=(10000,len(diff)))
        ci=np.quantile(diff[sample].mean(axis=1)*100,[.025,.975])
        assert np.allclose(ci,a[split]['budget']['2048']['vs_restart']['continue']['ci_pp'])
        for arm in ('gate','fallback','candidate'):
            vals=[x['extra'][arm] for x in rows]
            m=a[split]['extra'][arm]['stats']
            assert (m['correct'],m['used'])==(sum(x['hit'] for x in vals),sum(x['used'] for x in vals))
    print('PASS hybrid, strict grading and paired bootstrap')
    print('PASS eligibility, scoring, paired transitions, exact p and token caps')

def offline():
    from followup.replay import hard
    data=get(R/'offline.json')
    rows=hard()
    assert [r[0] for r in rows]==data['ids']
    for k in ['2','4']:
        ref=get('runs/p0b/hard-tokens.json')[k]
        stats=data[k]['primary']
        assert stats['margin']['counts']==ref['metrics']['margin']['counts']
        assert [x['margin']['correct'] for x in data[k]['reorder']]==[x['margin'] for x in ref['permutations']]
        for name,s in stats.items():
            used=0;hits=[]
            for n,(_,_,y,t) in zip(s['counts'],rows,strict=True):
                assert 1<=n<=8
                if name.startswith('stop') and n>int(name[-1]):
                    assert any(a is not None for a,c in t[:int(name[-1])])
                chosen=[a for a,c in t[:n] if a is not None]
                hits.append(int(bool(chosen) and max(chosen,key=chosen.count)==y))
                used+=sum(c for a,c in t[:n])
            assert hits==s['hits'] and sum(hits)==s['correct']
            assert used+s['partial']==s['used']==ref['cap']-s['unused']
    print('PASS margin baseline, stops, votes and budgets')
if __name__=='__main__':
    import sys
    partial='--partial' in sys.argv
    online(partial)
    offline()
    if '--deep' in sys.argv:
        import contextlib,io
        from p0c.offline import analyze
        with contextlib.redirect_stdout(io.StringIO()):replayed=analyze()
        assert replayed==get(R/'offline.json')
        print('PASS refitted calibration, policies and all 32 paired permutations')
    if not partial:
        from p0c.replication import main as validate_replication
        from p0c.diagnostics import run as validate_diagnostics
        validate_replication()
        validate_diagnostics()
        from p0c.format_check import run as validate_format
        validate_format()
        if (R/'SHA256SUMS').exists():
            print('SHA-256 checks',check_hashes(R/'SHA256SUMS'))
