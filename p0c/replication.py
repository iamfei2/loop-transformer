"""Score or read-only audit of the 326-question prospective replication."""
import calendar,hashlib,json,math,statistics,sys,time
import numpy as np
from p0c.core import DIES,CUE,R,get,save,norm
from p0c.confirm import S,make_holdout
from p0c.results import read_tokens,assess,metrics,hybrid,pair,tok
from followup.verify import scalar,check_hashes

def pick(c,f,prefer=False):
    use_c=prefer or f['pred'] is None
    choice=c if use_c else f
    return dict(**(choice|{'used':c['used']+(0 if prefer else f['used'])}),
                selected='candidate' if use_c else 'continue')

def evaluate(key,first,cand,con,y,cue):
    base=assess(first,y,[],'initial',cue,2048)
    row=dict(base=base,y=y)
    if cand is None:return row
    prior=first['tokens']
    z=hybrid(dict(finish=cand,**{'continue':con}),prior,cue,y)
    c=z['candidate']
    main=assess(con,y,prior,'continue',cue,2048)
    after=assess(con,y,prior,'continue',cue,2048-c['used'])
    late=assess(con,y,prior,'continue',cue,1984)
    hybrid_out=pick(c,after)
    gated=pick(c,after,(z['confidence'] or 0)>=.8)
    for name,v in [('fallback',hybrid_out),('gate',gated)]:
        assert all(v[k]==z[name][k] for k in ('hit','used','pred'))
    row['actions']={'continue':main,'candidate':c,'fallback':hybrid_out,'gate':gated,
                    'reserve':late if late['pred'] is not None else pick(c,late)}
    row['confidence']=z['confidence']
    return row

def audit_decisions(row,first,cand,con,cue):
    # Rebuild both alternatives directly from the decoded raw tokens, without assess().
    prefix=first['tokens']
    answer=scalar(read_tokens(cue+cand['tokens']))
    cost=len(cue)+len(cand['tokens'])
    assert cost<=64 and len(prefix)==2048
    for name,v in row['actions'].items():
        if name=='candidate' or (name=='gate' and (row['confidence'] or 0)>=.8):
            expected,spent,cut=answer,cost,cand['finish']=='length'
        else:
            available={'continue':2048,'reserve':1984}.get(name,2048-cost)
            ids=con['tokens'][:available]
            pred=scalar(read_tokens(prefix+ids))
            use_c=name!='continue' and pred is None
            spent=len(ids)+(cost if name in ('fallback','gate') or use_c else 0)
            expected=answer if use_c else pred
            cut=cand['finish']=='length' if use_c else con['finish']=='length' or len(con['tokens'])>available
        assert (expected,spent,int(expected==row['y']),cut)==(v['pred'],v['used'],v['hit'],v['cut'])
        assert spent<=2048

def validate_batch(p,items):
    d=int(p.name)
    sm=get(p/'smoke.json')
    cue=tok.encode(CUE,add_special_tokens=False).ids
    assert sm['die']==d and scalar(sm['text'])=='42' and cue==sm['cue'] and len(cue)==22
    state=get(p/'status.json')
    assert state['phase']=='COMPLETE'
    batch={a:get(p/(a+'.json')) for a in ('initial','candidate','continue')}
    first=batch['initial']['rows']
    expected=[r['id'] for r in items]
    assert list(first)==expected
    needed=[k for k in expected if first[k]['finish']=='length' and scalar(read_tokens(first[k]['tokens'])) is None]
    assert state['eligible']==len(needed)
    for arm,data in batch.items():
        assert data['die']==d and data['arm']==arm and data['seconds']>0
        assert list(data['rows'])==(expected if arm=='initial' else needed)
        for r in items:
            k=r['id']
            if k not in data['rows']:continue
            v=data['rows'][k]
            msg='<|im_start|>user\n'+r['q']+' Solve the problem and present the final answer in \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            ids=tok.encode(msg,add_special_tokens=False).ids
            assert ids==sm['prompt_ids'][k]
            if arm!='initial':ids+=first[k]['tokens']
            if arm=='candidate':ids+=cue
            assert v['prompt']==len(ids) and v['prompt_sha']==hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            assert v['seed']==r['seed']+(arm!='initial')
            assert v['limit']==(42 if arm=='candidate' else 2048)
            assert 0<len(v['tokens'])==len(v['logp'])<=v['limit']
            assert all(math.isfinite(z) and z<.0001 for z in v['logp'])
            assert v['finish']=='stop' or (v['finish']=='length' and len(v['tokens'])==v['limit'])
            text=read_tokens(v['tokens'])
            assert text==v['text'] or (v['finish']=='length' and text.endswith('�') and text.rstrip('�').rstrip()==v['text'].rstrip())
    return cue,batch

def report(rows):
    idx=[k for k in rows if 'actions' in rows[k]]
    base=[v['base'] for v in rows.values()]
    ref=[rows[k]['actions']['continue'] for k in idx]
    allref=[v['actions']['continue'] if 'actions' in v else v['base'] for v in rows.values()]
    table=dict(initial=metrics(base),eligible=len(idx),policies={})
    for a in rows[idx[0]]['actions']:
        sub=[rows[k]['actions'][a] for k in idx]
        whole=[v['actions'][a] if 'actions' in v else v['base'] for v in rows.values()]
        full=metrics(whole)
        full['used']=sum(x['used'] for x in sub)+table['initial']['used']
        strict=lambda x:dict(hit=int(x['hit'] and not x['cut']))
        table['policies'][a]=dict(subset=metrics(sub),full=full,pair=pair(sub,ref),
          full_pair=pair(whole,allref),strict_pair=pair(list(map(strict,sub)),list(map(strict,ref))),
          wins=[k for k,v,w in zip(idx,sub,ref) if v['hit']>w['hit']],
          losses=[k for k,v,w in zip(idx,sub,ref) if v['hit']<w['hit']])
    test=table['policies']['fallback']['pair']
    diff=np.array([rows[k]['actions']['fallback']['hit']-rows[k]['actions']['continue']['hit'] for k in idx])
    w,l=(int(np.sum(diff==s)) for s in [1,-1])
    assert test['w']==w and test['l']==l
    ci=np.percentile(diff[np.random.default_rng(24813).integers(len(diff),size=(10000,len(diff)))].mean(axis=1)*100,[2.5,97.5])
    assert np.allclose(ci,test['ci_pp'])
    assert test['exact_p']==min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    table['supported']=w>l and test['exact_p']<.05
    return table

def main(write=False):
    check_hashes(S/'frozen.sha256')
    assert (S/'driver.log').read_text().splitlines()[-1]=='exit=1'
    assert (S/'retry9.log').read_text().splitlines()[-1]=='exit=0'
    assert 'EADDRINUSE' in get(S/'9/status.failed.json')['trace']
    questions,labels=make_holdout()
    assert questions==get(S/'fresh.json') and labels==get(S/'labels.json')
    assert len({norm(r['q']) for r in questions+get(R/'fresh.json')})==710
    import pyarrow.parquet as pq
    from pathlib import Path
    src={f.stem:pq.read_table(f).to_pylist() for f in Path('inputs/math').glob('*.parquet')}
    for k,y in labels.items():
        name,i=k.split('/')
        assert scalar(src[name][int(i)]['solution'])==y
    rows={};eq={}
    samples=[json.loads(v)['dies'] for v in (S/'devices.jsonl').read_text().splitlines()]
    for d in DIES:
        folder=S/str(d)
        cue,b=validate_batch(folder,questions[d-8::8])
        for k,v in b['initial']['rows'].items():
            c=b['candidate']['rows'].get(k)
            z=b['continue']['rows'].get(k)
            row=evaluate(k,v,c,z,labels[k],cue)
            row['die']=d
            assert row['base']['pred']==scalar(read_tokens(v['tokens']))
            if c:audit_decisions(row,v,c,z,cue)
            rows[k]=row
        log=S/('die9.retry.log' if d==9 else f'die{d}.log')
        start=calendar.timegm(time.strptime(log.read_text().split(' loading {')[0].splitlines()[-1],'%Y-%m-%dT%H:%M:%S'))
        z=[x[str(d)] for x in samples if str(d) in x and x[str(d)]['phase'] in ('initial','candidate','continue')]
        eq[str(d)]=dict(start=start,end=get(folder/'status.json')['t'],core_avg=statistics.mean(x['core'] for x in z),
           samples=len(z),temp_max=max(x['temp'] for x in z),hbm_peak_mib=max(x['hbm'] for x in z),
           input={a:sum(v['prompt'] for v in x['rows'].values()) for a,x in b.items()},
           timing={a:x['seconds'] for a,x in b.items()},peak_bytes=max(x['peak'] for x in b.values()))
    rows={x['id']:rows[x['id']] for x in questions}
    stats=report(rows)
    for name,val in [('scored',rows),('summary',stats),('equipment',eq)]:
        f=S/(name+'.json')
        if write and not f.exists():save(f,val)
        assert get(f)==val
    print('PASS train gold, eligibility, prompt IDs, generations, fallback costs, paired CI and exact p')
    print('initial',stats['initial'],'eligible',stats['eligible'],'supported',stats['supported'])
    for a,x in stats['policies'].items():print(a,x['subset'],x['pair'])
if __name__=='__main__':main('--write' in sys.argv)
