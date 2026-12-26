"""Post hoc sensitivity. Never overwrite primary scores or use labels in the parser."""
import re,sys
from followup.verify import scalar
from p0c.core import DIES,get,save,R,inherited
from p0c.confirm import S
from p0c.results import read_tokens,pair

def relaxed(text):
    primary=scalar(text)
    if primary is not None:return primary
    part=text.rpartition(r'\boxed')[2].lstrip()
    if r'\boxed' not in text or not part.startswith('{'):return None
    depth=1
    for j,c in enumerate(part[1:],1):
        if c=='{':depth+=1
        if c=='}':depth-=1
        if not depth:break
    if depth:return None
    # Accept simple presentation wrappers. Do not evaluate arithmetic, infer choices or
    # search through scratch work for a matching number.
    s=part[1:j].replace('\\ ',' ').replace('\\,',' ').strip()
    for _ in range(3):
        s=re.sub(r'\\(?:textbf|text|mathrm|mathbf)\{([^{}]*)\}',r' \1 ',s).strip()
    s=re.sub(r'^\([A-E]\)\s*','',s)
    s=re.sub(r'^[a-zA-Z]\s*=\s*','',s)
    if not re.fullmatch(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.0+)?',s):return None
    return str(int(s.split('.')[0].replace(',','')))

def cases(folder):
    records=get(folder/'scored.json')
    out={}
    for d in DIES:
        path=folder/str(d)
        init=get(path/'initial.json')['rows']
        if folder==R:init.update(inherited(d))
        cue=get(path/'smoke.json')['cue']
        con=get(path/'continue.json')['rows']
        raw=get(path/('finish.json' if folder==R else 'candidate.json'))['rows']
        for k,v in con.items():
            prior=init[k]['tokens']
            candidate=raw[k]
            small=candidate['tokens'][:64-len(cue)]
            allowance=2048-len(small)-len(cue)
            y=records[k]['y']
            def item(ids,cut):
                text=read_tokens(ids)
                pred=relaxed(text)
                return dict(hit=int(pred==y),pred=pred,cut=cut,raw=scalar(text))
            first=item(prior,True)
            base=item(prior+v['tokens'],v['finish']=='length')
            early=item(prior+v['tokens'][:allowance],v['finish']=='length' or len(v['tokens'])>allowance)
            cand=item(prior+cue+small,candidate['finish']=='length' or len(candidate['tokens'])>len(small))
            fixed=early if early['raw'] is not None else cand
            adaptive=early if early['pred'] is not None else cand
            original=records[k]['extra']['fallback'] if folder==R else records[k]['actions']['fallback']
            assert fixed['raw']==original['pred']
            out[k]=dict(split=records[k].get('split','holdout'),first=first,base=base,fixed=fixed,adaptive=adaptive,
                        y=y,primary_win=original['hit']>int(base['raw']==y))
    return {k:out[k] for k in records if k in out}

def summarize(rows):
    summary={'n':len(rows),'changed_initial_trigger':[k for k,x in rows.items() if x['first']['pred'] is not None]}
    # Retain every originally eligible question to isolate grading from trigger changes.
    for arm in ('fixed','adaptive'):
        cur=[x[arm] for x in rows.values()]
        prev=[x['base'] for x in rows.values()]
        strict=lambda xs:[dict(hit=int(v['hit'] and not v['cut'])) for v in xs]
        summary[arm]=dict(correct=sum(x['hit'] for x in cur),base=sum(x['hit'] for x in prev),
          strict_correct=sum(x['hit'] for x in strict(cur)),strict_base=sum(x['hit'] for x in strict(prev)),
          pair=pair(cur,prev),strict_pair=pair(strict(cur),strict(prev)),
          wins=[k for k,x in rows.items() if x[arm]['hit']>x['base']['hit']],
          losses=[k for k,x in rows.items() if x[arm]['hit']<x['base']['hit']],
          now_tied=[k for k,x in rows.items() if x['primary_win'] and x['base']['hit']==x[arm]['hit']])
    return summary

def run(write=False):
    assert relaxed(r'\boxed{\textbf{(D)} \ 18}')=='18' and relaxed(r'\boxed{n = 5}')=='5'
    assert relaxed(r'\boxed{\textbf{(D)} \text{ 13}}')=='13'
    for text in [r'\boxed{13} \boxed{x=7',r'\boxed{x=12/3}',r'\boxed{(A)}',r'n=17',r'\boxed{2,3}']:
        assert relaxed(text) is None
    rows={**cases(R),**cases(S)}
    assert len(rows)==241
    report={label:summarize({k:x for k,x in rows.items() if x['split']==label})
            for label in ('fresh','dev','holdout')}
    path=S/'format-check.json'
    val=dict(report=report,rows=rows)
    if write and not path.exists():save(path,val)
    assert get(path)==val
    # Fully regrade initial outputs too, reapplying the trigger without using labels.
    changed={}
    for loc,name in ((R,'fresh'),(S,'holdout')):
        init={k:v for d in DIES for k,v in get(loc/str(d)/'initial.json')['rows'].items()}
        labels=get(loc/'labels.json')
        preds={k:relaxed(read_tokens(v['tokens'])) for k,v in init.items()}
        eligible={k:v for k,v in rows.items() if v['split']==name and v['first']['pred'] is None}
        assert set(eligible)=={k for k,v in init.items() if v['finish']=='length' and preds[k] is None}
        before=sum(preds[k]==y for k,y in labels.items())
        stats=summarize(eligible)
        stats.update(initial=before,full_base=before+stats['adaptive']['base'],
                     full_fallback=before+stats['adaptive']['correct'],total=len(init))
        changed[name]=stats
    file=S/'retrigger.json'
    if write and not file.exists():save(file,changed)
    assert get(file)==changed
    if write:print(changed)
    print('PASS supplementary format sensitivity on 241 paired trajectories')
if __name__=='__main__':run('--write' in sys.argv)
