"""Score each natural prefix once. No new inference here."""
from collections import Counter
from statistics import mean
import math,time,calendar
from tokenizers import Tokenizer
from p0c.core import *
from followup.replay import compare
tok=Tokenizer.from_file('inputs/Qwen3-8B/tokenizer.json')
budgets=(256,512,1024,2048)
def read_tokens(ids):return tok.decode(ids,skip_special_tokens=True)
def assess(x,y,prior,arm,cue,budget):
    hint=cue if arm in ('finish','early') else []
    past=prior[:1792] if arm=='early' else prior if arm in ('continue','finish') else []
    limit=budget-len(hint)
    ids=x['tokens'][:limit]
    pred=parse(read_tokens(past+hint+ids))
    cut=len(x['tokens'])>limit or x['finish']=='length'
    return dict(pred=pred,hit=int(pred==y),used=len(ids)+len(hint),cut=cut)
def hybrid(arms,prior,cue,y):
    finish=arms['finish']
    cand=assess(finish,y,prior,'finish',cue,64)
    p=None
    for n in range(1,cand['used']-len(cue)+1):
        v=parse(read_tokens(cue+finish['tokens'][:n]))
        if v is not None:
            if v==cand['pred']:p=math.exp(mean(finish['logp'][:n]))
            break
    follow=assess(arms['continue'],y,prior,'continue',cue,2048-cand['used'])
    v=follow['pred'] or cand['pred']
    fallback=dict(hit=int(v==y),pred=v,used=follow['used']+cand['used'])
    gated=cand if p is not None and p>=.80 else fallback
    return dict(candidate=cand,confidence=p,fallback=fallback,gate=gated)
def metrics(out):
    return dict(n=len(out),correct=sum(x['hit'] for x in out),parsed=sum(x['pred'] is not None for x in out),
                used=sum(x['used'] for x in out),cut=sum(x.get('cut',False) for x in out),
                strict=sum(x['hit'] and not x.get('cut',False) for x in out))
def pair(a,b):return compare([x['hit'] for x in a],[x['hit'] for x in b])
def summarize(sub):
    assert sub
    out={}
    for b in budgets:
        cells={a:[r['actions'][str(b)][a] for r in sub] for a in ARMS}
        out[str(b)]={'arms':{a:metrics(v) for a,v in cells.items()},
                     'vs_restart':{a:pair(cells[a],cells['restart']) for a in ('continue','finish')},
                     'continue_vs_finish':pair(cells['continue'],cells['finish'])}
    best=max(ARMS,key=lambda a:out['2048']['arms'][a]['correct'])
    hybrid_out={}
    for a in ['candidate','gate','fallback']:
        vals=[x['extra'][a] for x in sub]
        m=metrics(vals)
        if a!='candidate':  # A candidate can be retained even after a truncated second attempt.
            del m['cut'],m['strict']
        hybrid_out[a]={'stats':m,'vs_best':pair(vals,cells[best])}
    confident=[x['extra']['candidate'] for x in sub if (x['extra']['confidence'] or 0)>=.8]
    return dict(n=len(sub),budget=out,extra=hybrid_out,high_confidence=metrics(confident),best=best,
                patterns=dict(Counter(''.join(str(r['actions']['2048'][a]['hit']) for a in ARMS) for r in sub)))
def make():
    gold=get(R/'labels.json')
    gold.update({r['id']:r['y'] for r in get('runs/p0b/answers.json')})
    new=get(R/'fresh.json')
    dev=get(R/'dev.json')
    results={}
    for d in DIES:
        path=R/str(d)
        cue=get(path/'smoke.json')['cue']
        assert read_tokens(cue)==CUE
        stored={name:get(path/(name+'.json'))['rows'] for name in ('initial','early',*ARMS)}
        old=inherited(d)
        for label,panel in (('fresh',new),('dev',dev)):
            for r in panel[d-8::8]:
                key=r['id'];y=gold[key]
                first=(stored['initial'] if label=='fresh' else old)[key]
                base=assess(first,y,[],'initial',cue,2048)
                v=dict(id=key,split=label,die=d,y=y,base=base)
                if key in stored['early']:
                    v['early']=assess(stored['early'][key],y,first['tokens'],'early',cue,256)
                    v['early']['used']+=1792
                if base['cut'] and base['pred'] is None:
                    arms={a:stored[a][key] for a in ARMS}
                    v['actions']={str(b):{a:assess(x,y,first['tokens'],a,cue,b) for a,x in arms.items()} for b in budgets}
                    v['extra']=hybrid(arms,first['tokens'],cue,y)
                results[key]=v
    assert len(results)==len(new)+len(dev)
    fresh=[results[r['id']] for r in new]
    early=[v for v in fresh if 'early' in v]
    base=[v['base'] for v in fresh]
    early_all=[v.get('early',v['base']) for v in fresh]
    agg=dict(initial=metrics(base),early=dict(eligible=len(early),all=metrics(early_all),
         pair=pair(early_all,base),targeted=metrics([r['early'] for r in early]),before=metrics([r['base'] for r in early])))
    for label in ('fresh','dev'):
        sub=[r for r in results.values() if r['split']==label and 'actions' in r]
        agg[label]=summarize(sub)
    agg['full']={}
    for a in ARMS:
        inc=agg['fresh']['budget']['2048']['arms'][a]
        agg['full'][a]=dict(correct=agg['initial']['correct']+inc['correct'],used=agg['initial']['used']+inc['used'])
    def outcomes(arm):
        return [r['actions']['2048'][arm] if 'actions' in r else r['base'] for r in fresh]
    agg['full_pair']=pair(outcomes('continue'),outcomes('restart'))
    save(R/'scored.json',results)
    save(R/'summary.json',agg)
    return agg
def equipment():
    sample=[json.loads(s) for s in (R/'devices.jsonl').read_text().splitlines() if s.strip()]
    out={}
    for d in DIES:
        path=R/str(d)
        sm=get(path/'smoke.json')
        a,b,c=get(path/'timing.json')
        z=[s['dies'][str(d)] for s in sample if str(d) in s['dies'] and s['dies'][str(d)]['phase'] not in ('COMPLETE','loading')]
        times={k:get(path/(k+'.json')) for k in ('initial','early',*ARMS)}
        start=calendar.timegm(time.strptime((R/f'die{d}.log').read_text().split(' loading {')[0].splitlines()[-1],'%Y-%m-%dT%H:%M:%S'))
        out[d]=dict(start=start,end=get(path/'status.json')['t'],core_avg=mean(s['core'] for s in z),
            samples=len(z),temp_max=max(s['temp'] for s in z),cpus=sm['cpus'],hbm_peak_mib=max(s['hbm'] for s in z),
            blank_delta=max(c['bg'])-max(a['bg']),own=max(b['extra']),spill=max(b['bg'])-.5*(max(a['bg'])+max(c['bg'])),
            peak_bytes=max(v['peak'] for v in times.values()),timing={k:v['seconds'] for k,v in times.items()},
            input={k:sum(x['prompt'] for x in v['rows'].values()) for k,v in times.items()})
    save(R/'equipment.json',out)
    return out
if __name__=='__main__':
    x=make()
    print('base',x['initial'],'early',x['early'])
    for k in ('fresh','dev'):print(k,x[k]['budget']['2048'],x[k]['extra'])
    equipment()
