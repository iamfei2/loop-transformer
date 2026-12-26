"""P0-D2 exploratory replay. No new tokens, queue state or wall time inferred."""
from bisect import bisect_right
import sys
from p0d.verify import decode,integer
from p0d.clean import S
from p0e.core import *

def replay():
    old=get(S/'scored.json')
    times=(10,16,20,30,32,40,50,58,60.5,62,64)
    paths=['hot-rewind','hot-tail']
    rows={}
    for d in DIES:
        root=S/str(d)
        init=get(root/'initial.json')['rows']
        direct=get(root/'hot-direct.json')['parts']['natural']
        ticks=direct['steps']
        short={m:get(root/(m+'.json'))['parts']['short']['rows'] for m in paths}
        for k,v in direct['rows'].items():
            t=init[k]['tokens']; ids=v['tokens']
            gold=old[k]['y']
            i=ticks.index(round(v['first'],6))
            assert ticks.index(round(v['last'],6))-i+1==len(ids)
            vals={}
            for second in times:
                n=min(len(ids),max(0,bisect_right(ticks,second)-i))
                pred=integer(decode(t+ids[:n]))
                vals[str(second)]=dict(n=n,hit=int(gold==pred),pred=pred)
            assert vals['64']['pred']==old[k]['hot-direct']['pred']
            a=dict(repeat=repeat(t),seconds=vals,finish=v['finish'],last=v['last'])
            for arm,z in short.items():
                before=old[k][arm]['hit']
                if k not in z:
                    a[arm]=dict(before=before,after=before,used=0,old=0)
                    continue
                ans=z[k]['tokens']
                n=min(16,len(ans))
                for j in range(1,n+1):
                    if closed(decode(ans[:j])) is not None:
                        n=j;break
                p=parse_short(decode(ans[:n]))
                a[arm]=dict(before=before,after=int(p==gold),pred=p,used=n,old=len(ans))
            rows[k]=a
    out={}
    for name,g in [('all',list(rows.values())),('repeat',[a for a in rows.values() if a['repeat']])]:
        curve={}
        for t in times:
            vals=[a['seconds'][str(t)] for a in g]
            curve[str(t)]=dict(correct=sum(x['hit'] for x in vals),parsed=sum(x['pred'] is not None for x in vals),
                tokens=sum(x['n'] for x in vals),stopped_correct=sum(a['finish']=='stop' and a['last']<=t and
                a['seconds']['64']['hit'] for a in g))
        out[name]=dict(n=len(g),curve=curve)
        for arm in paths:
            out[name][arm]={key:sum(x[arm][key] for x in g) for key in ['before','after','used','old']}
    return dict(groups=out,items=rows)

if __name__=='__main__':
    obj=replay()
    f=E/'replay.json'
    if '--write' in sys.argv and not f.exists():save(f,obj)
    assert get(f)==obj
    print(obj['groups'])
