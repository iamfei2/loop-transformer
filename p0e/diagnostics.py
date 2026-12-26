"""Check attribution and numerical drift before interpreting exact wins."""
from collections import Counter
from p0e.core import *

def compare(rows,a,b):
    out=Counter();events=[]
    for d in DIES:
        def load(c):return get(E/str(d)/(c+'.json'))['parts'].get('natural',{}).get('rows',{})
        first,second=load(a),load(b)
        for k,v in rows.items():
            if not v['eligible'] or v['die']!=d:continue
            u=first.get(k,{}).get('tokens',[])
            w=second.get(k,{}).get('tokens',[])
            n=min(len(u),len(w))
            same='not_both' if not n else 'match' if u[:n]==w[:n] else 'drift'
            out[same]+=1
            z=v[a]['hit']-v[b]['hit']
            result='win' if z>0 else 'loss' if z<0 else 'tie'
            out[result]+=1
            group='flag' if v['repeat'] else 'unflag'
            out[group+'_'+result]+=1
            if not z:continue
            winner,loser=(a,b) if z>0 else (b,a)
            reason='missing' if v[loser]['pred'] is None else 'wrong'
            out[result+'_'+same]+=1
            out[result+'_'+reason]+=1
            out[result+'_'+v[winner]['branch']]+=1
            events.append(dict(id=k,die=d,result=result,prefix=same,common_length=n,
                winning_branch=v[winner]['branch'],losing_status=reason))
    return dict(counts=dict(out),discordant=events)

def build(rows):
    return {f'{a}_vs_{b}':compare(rows,a,b)
        for t in BUDGETS for a,b in [(f'tail-{t}',f'direct-{t}'),(f'tail-{t}','short'),
            (f'repeat-{t}',f'fifo-{t}'),(f'live-{t}',f'repeat-{t}'),(f'repeat-{t}',f'tail-{t}')]}
