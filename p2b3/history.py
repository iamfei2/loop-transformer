"""Use only the two P2-B1 training/validation panels. Never read new evaluation labels."""
from p2.core import R as OLD,MODELS,verified,checksum,folder,pre,decode,get,Path
from p0f.analysis import unpack,compress
from p0g.score import canonical
from p2b3.select import info,features,policy
from p2b2.learn import boost
from followup.verify import check_hashes
from statistics import mean
from p1.sensitivity import integrate
import numpy as np
from p2.core import save
from collections import defaultdict
import sys
R=Path('runs/p2b3')
STATE=Path('.runtime/p2b3')

def extract(s):
    """Timestamped observable prefixes, equality, unsupervised features and separate labels."""
    data=[]
    for pack in unpack(OLD/f'collect-{s}.json.gz')['packs']:
        root=folder(s,'collect',pack['w'],pack['d'])
        rows={r['id']:r for r in pack['rows']}
        for j in range(27):
            f=f'{j}-grid.json';path=root/f
            assert verified(path) and checksum(path)==pack['hashes'][f]
            z=get(path);req=z['requests'];events=defaultdict(list)
            nat={v['k']:v for v in req.values() if v['index']==-1}
            for t,rid,n,p in z['events']:
                v=req[rid];k=v['k'];i=v['index']
                event=rows[k]['arms']['grid']['events'][len(events[k])]
                assert event[0]==t and event[2]==i
                c=None;tail=''
                if i>=0:
                    body=pre(s)+decode(s,nat[k]['tokens'][:v['prefix_n']])
                    c=info(p,i,body,n);tail=body[-512:]
                    if c:assert c['phase']==rows[k]['points'][i]['x']['thinking']
                events[k].append([event,c,tail])
            for k in nat:
                r=rows.pop(k)
                assert [a[0] for a in events[k]]==r['arms']['grid']['events']
                data.append(dict(id=k,w=pack['w'],split=r['split'],log=events[k]))
        assert not rows
    return data

def fit(rows):
    x=[];y=[]
    for r in rows:
        assert r['split']=='train'
        seen=[];labels=[]
        for (_,hit,i),c,tail in r['log']:
            if not c:continue
            seen.append(c)
            for old,h in zip(seen[:-1],labels,strict=True):
                if old['v']==c['v']:
                    assert h==hit
                    continue
                x.append(features(seen,old,tail))
                y.append(hit-h)
            labels.append(hit)
    print('training pairs',len(x),len(x[0]),'improvements / harms',y.count(1),y.count(-1),flush=True)
    return dict(boost(np.array(x,dtype=float),np.array(y,dtype=float)),n=len(x),up=y.count(1),down=y.count(-1))

def replay(row,arm,model):
    old=None;seen=[];out=[]
    for event,c,tail in row['log']:
        if event[2]<0 or arm=='raw':
            out.append(event)
            continue
        if not c:continue
        if arm=='oracle':
            if event[1]:out.append(event)
            continue
        seen.append(c)
        if policy(arm,seen,old,tail,model):
            out.append(event);old=c
    return integrate(out,0,128)

def run(s):
    p=STATE/f'{s}-train.json.gz'
    if not p.exists():compress(p,extract(s))
    rows=unpack(p)
    assert len(rows)==len({(r['id'],r['w']) for r in rows})==10240
    tr,va=([r for r in rows if r['split']==name] for name in ('train','valid'))
    assert (len(tr),len(va))==(8192,2048) and not {r['id'] for r in tr}&{r['id'] for r in va}
    model=fit(tr)
    p=R/f'{s}-model.json'
    if not p.exists():save(p,model)
    assert get(p)==model
    curves={a:[replay(r,a,model) for r in va] for a in ('raw','grid','vote','select','oracle')}
    def paired(b):
        diff=defaultdict(list)
        for r,u,v in zip(va,curves['select'],curves[b],strict=True):diff[r['id']].append(100*(u-v))
        assert len(diff)==1024 and all(len(x)==2 for x in diff.values())
        values=np.array([mean(x) for x in diff.values()])
        rng=np.random.default_rng(173852)
        dist=np.concatenate([values[rng.integers(len(values),size=(100,len(values)))].mean(axis=1) for _ in range(100)])
        return dict(pp=float(values.mean()),ci95=np.percentile(dist,[2.5,97.5]).tolist())
    result=dict(training_pairs=model['n'],auc={a:mean(v) for a,v in curves.items()},
                select_minus={a:paired(a) for a in ('grid','vote')})
    print(s,result)
    return result
if __name__=='__main__':
    check_hashes(OLD/'collect.sha256')
    results={s:run(s) for s in MODELS}
    p=R/'development.json'
    if not p.exists():save(p,results)
    assert get(p)==results
