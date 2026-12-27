"""Read P0-G locally, keep only correctness and time in the portable replay."""
import math,sys,json,logging
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from p0g.core import G,DATA,DIES,folder,Path,verified,get,save
from p0f.analysis import cluster,at,compress,unpack
from p0g.score import canonical
from p0g.check import check_hashes
ROOT=Path('runs/p1')
def integrate(log,lo,hi,dist='uniform'):
    if dist=='discrete':
        return sum(at(log,t)==1 for t in (16,32,64))/3
    def cdf(t):
        x=min(hi,max(lo,t))-lo
        if dist=='exp16':return math.expm1(-x/16)/math.expm1(-(hi-lo)/16)
        if dist=='beta31':return (x/(hi-lo))**3
        assert dist=='uniform'
        return x/(hi-lo)
    return sum(cdf(log[i+1][0] if i+1<len(log) else hi)-cdf(t) for i,(t,p,_) in enumerate(log) if p==1)
@lru_cache(maxsize=20000)
def parse_latex(s):
    from math_verify import parse,LatexExtractionConfig
    if len(s)>1024 or '$' in s.strip().strip('$'):return []
    return parse(r'\boxed{'+s.strip().strip('$')+'}',extraction_config=[LatexExtractionConfig()],
                 fallback_mode='no_fallback',parsing_timeout=2)
def judge(pair):
    from math_verify import verify
    x,y=pair
    if canonical(x)==canonical(y):return 1,'exact'
    try:
        a=parse_latex(y);b=parse_latex(x)
        if not a or not b:return 0,'unparsed'
        match=verify(a,b,strict=True,timeout_seconds=2)
        return int(match),'added' if match else 'different'
    except Exception:return 0,'error'
def replay(rows):
    out={}
    for kind in ('exact','augmented'):
        out[kind]={}
        for dist in ('uniform','exp16','beta31','discrete'):
            vals=[];u=v=0.
            for r in rows:
                a,b=[integrate(r[kind][k],2,64,dist) for k in ('progress','once')]
                u+=a;v+=b;vals.append((r['id'],a-b))
            z=cluster(vals)
            out[kind][dist]=dict(z,once=v/len(vals),progress=u/len(vals))
    return out
def run():
    check_hashes(G/'SHA256SUMS');check_hashes(DATA/'data.sha256')
    y=get(DATA/'labels.json');logs=[];pairs=set()
    for pack in unpack(G/'events.json.gz')['packs']:
        w,d=pack['w'],pack['d'];root=folder(w,d)
        raw={}
        for f,h in pack['hashes'].items():
            if not f.startswith('initial') and not f.endswith(('-progress.json','-once.json')):continue
            p=root/f
            assert verified(p) and p.with_suffix('.sha').read_text().strip()==h
            z=get(p)
            if f.startswith('initial'):
                for k,x in z['rows'].items():
                    raw[k]=dict(initial=x['parsed'],once=[],progress=[])
            else:
                for t,rid,n,x in z['events']:
                    r=z['requests'][rid]
                    raw[r['k']][z['arm']].append([t,x,r['index']])
        for r in pack['rows']:
            if not r['fresh']:continue
            k=r['id'];row=raw[k]
            for a in ('once','progress'):
                if r['trigger']:
                    events=[[t,int(canonical(x)==canonical(y[k])),i] for t,x,i in row[a]]
                    assert events==r['arms'][a]['events']
                else:
                    assert int(canonical(row['initial'])==canonical(y[k]))==r['initial']
                    row[a]=[[0,row['initial'],-1]] if row['initial'] else []
                pairs.update((x,y[k]) for t,x,i in row[a])
            logs.append((k,w,row))
    assert len(logs)==2853 and len(set((k,w) for k,w,r in logs))==2853
    logging.disable(logging.CRITICAL)
    print('regrade',len(pairs),flush=True)
    pairs=sorted(pairs)
    with ProcessPoolExecutor(6) as pool:
        lookup=dict(zip(pairs,pool.map(judge,pairs,chunksize=16),strict=True))
    output=[]
    for k,w,row in logs:
        z=dict(id=k,seed=w,exact={},augmented={})
        for a in ('once','progress'):
            z['exact'][a]=[[t,int(canonical(x)==canonical(y[k])),i] for t,x,i in row[a]]
            z['augmented'][a]=[[t,lookup[x,y[k]][0],i] for t,x,i in row[a]]
        output.append(z)
    scores=replay(output)
    assert abs(scores['exact']['uniform']['delta_pp']-get(G/'summary.json')['groups']['clean']['effects']['progress-once']['all']['delta_pp'])<1e-9
    compress(ROOT/'sensitivity.json.gz',output)
    save(ROOT/'sensitivity.json',dict(effects=scores,unique_pair_status=dict(Counter(v[1] for v in lookup.values()))))
    print(scores)
if __name__=='__main__':run()
