"""Break down the historical non-thinking state and losses without publishing text."""
from p2.core import *
from p0f.analysis import unpack
from p0g.score import canonical
from p2.check import ticks_of
from collections import Counter
import re
from p1.sensitivity import integrate
from statistics import mean
OUT=Path('runs/p2b2')
def analyze(s):
    counts=Counter()
    scores={k:[] for k in ['grid','guard7','integer','protect_integer','integer_outside']}
    for pack in unpack(R/f'collect-{s}.json.gz')['packs']:
        root=folder(s,'collect',pack['w'],pack['d'])
        rows={r['id']:r for r in pack['rows'] if r['split']=='valid'}
        for j in range(27):
            f=f'{j}-grid.json'
            assert checksum(root/f)==pack['hashes'][f]
            z=get(root/f);req=z['requests']
            nat={v['k']:v for v in req.values() if v['index']==-1}
            answers={rid:p for ts,rid,n,p in z['events']}
            for k in nat.keys()&rows.keys():
                r=rows[k]
                values=[canonical(ans) for ts,rid,n,ans in z['events'] if req[rid]['k']==k]
                events=r['arms']['grid']['events']
                for name in scores:
                    log=[]
                    for event,value in zip(events,values,strict=True):
                        i=event[2]
                        if i>=0:
                            thinking=r['points'][i]['x']['thinking']
                            integer=bool(re.fullmatch(r'-?[0-9]+',value or ''))
                            if name=='guard7' and not thinking:continue
                            if not integer and (name=='integer' or (name=='protect_integer' and log) or (name=='integer_outside' and not thinking)):continue
                        log.append(event)
                    scores[name].append(integrate(log,0,128))
            for rid,v in req.items():
                k=v['k'];i=v['index']
                if i<0 or k not in rows:continue
                pt=rows[k]['points'][i]
                if pt['x']['thinking']:continue
                counts['outside']+=1
                text=pre(s)+decode(s,nat[k]['tokens'][:v['prefix_n']])
                closed='</think>' in text
                counts['closed' if closed else 'unknown']+=1
                ended=nat[k]['exit']<=z['marks'][i]['step']
                counts['already_stopped' if ended else 'still_decoding']+=1
                if not pt['x']['previous']:counts['no_answer']+=1
                delta=pt['y']['delta']
                if delta==1:counts['improve']+=1
                if delta==-1:
                    counts['harm']+=1
                    counts['harm_stopped' if ended else 'harm_live']+=1
                    value=canonical(answers[rid])
                    scalar=bool(re.fullmatch(r'-?[0-9]+',value or ''))
                    counts['harm_integer' if scalar else 'harm_other_format']+=1
                    if closed and r'\boxed' in text.rsplit('</think>',1)[1]:counts['harm_box_after_close']+=1
    assert all(len(v)==2048 for v in scores.values())
    return dict(counts=counts,auc={k:mean(v) for k,v in scores.items()})
if __name__=='__main__':
    data={s:analyze(s) for s in MODELS}
    path=OUT/'format.json'
    if not path.exists():save(path,data)
    assert data==get(path)
    print(data)
