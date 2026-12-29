"""Standalone cross-check of the released primary results using only Python's standard library.

Run from the repository root with python -B p2b4/recount.py after publication.
This does not import the serving engine, grading, training or statistics implementations.
"""
import gzip
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path('runs/p2b4')
SOURCES=('e2e','r1')
METHODS=('grid','repeat','select','fallback','guard7','joint','rank','lite')

def require(ok,message):
    if not ok:raise ValueError(message)

def read(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf8') as f:
        return json.load(f)

def verify_files():
    files=set()
    for line in (ROOT/'confirm.sha256').read_text(encoding='utf8').splitlines():
        expected,name=line.split('  ',1)
        p=Path(name)
        require(p.parent==ROOT and p.resolve()==Path.cwd()/p and p.name not in files,'unexpected archive path')
        require(hashlib.sha256(p.read_bytes()).hexdigest()==expected,'digest mismatch '+p.name)
        files.add(p.name)
    require(files=={'confirm-e2e.json.gz','confirm-r1.json.gz','gate.json','gate.sha','confirm.md','confirm.json'},'incomplete file list')

def integrate(events,mode):
    old=None;last=0.;credit=0.;available=0.;codes={};pool={}
    done=False
    for j,e in enumerate(events):
        t=e['t'];code=e['v']
        require(0<=last<=t<=128 and e['y'] in (0,1),'time or score')
        if old is not None:
            credit+=(t-last)*events[old]['y']
            available+=t-last
        last=t
        loc=e['d'][mode]
        require(type(loc)==int and -1<=loc<=j,'noncausal answer reference')
        if code>=0:require(codes.setdefault(code,e['y'])==e['y'],'inconsistent equality class')
        else:require(e['y']==0,'invalid hit')
        if e['i']==-1:
            require(loc==j,'natural answer suppressed')
            done=True
        else:
            require(not done,'post-terminal snapshot')
            if code<0:require(loc==-1,'invalid scalar accepted')
            else:
                pool[code]=j
                prev=old
                if mode==0:
                    require(loc==j,'missing grid update')
                elif mode in (2,3):
                    scores=e['r'] if mode==3 else e['l']
                    ordered=sorted(pool.values())
                    require(len(scores)==len(ordered) and all(math.isfinite(x) for x in scores),'bad score vector')
                    want=max(zip(scores,ordered))[1]
                    require(loc==(-1 if want==prev else want),'rank disagreement')
                elif mode==1:
                    changed=old is not None and code!=events[old]['v']
                    require(changed==(e['m'] is not None),'bad old/new comparison')
                    require(loc==(-1 if changed and e['m']<=0 else j),'select disagreement')
        if loc>=0:
            if e['i']>=0:require(events[loc]['v']>=0,'reference to malformed candidate')
            old=loc
    if old is not None:
        credit+=(128-last)*events[old]['y'];available+=128-last
    require(sum(codes.values())<=1,'multiple correct classes')
    return credit/128.,available/128.,int(old is not None and events[old]['y']),int(old is not None)

def recount(s,raw,expected,order):
    by_id=defaultdict(dict);positions=defaultdict(Counter)
    n=len(order)
    require(n>0 and n%192==0,"invalid panel size")
    groups=n//192
    costs=Counter();shots=Counter()
    for p in raw['packs']:
        d,w=p['die'],p['seed']
        require(8<=d<=15 and w in (0,1,2) and p['stage']==s and len(p['rows'])==groups*24,'unexpected pack')
        for j in range(groups):
            batch=p['rows'][24*j:24*(j+1)]
            stats=p['stats'][8*j:8*(j+1)]
            require(set(x['arm'] for x in stats)==set(METHODS),'arm coverage')
            for idx,st in enumerate(stats):
                a=st['arm'];positions[w,j,idx][a]+=1
                require(sum(r['arms'][a]['tokens'] for r in batch)==st['charged'],'accounting')
                costs[a]+=st['charged'];shots[a]+=st['requests']-24
            for k,r in enumerate(batch):
                ref=order[8*groups*k+8*j+(d-8+3*w)%8]
                require(r['id']==ref[0] and r['source']==ref[1] and r['seed']==w,'wrong question, source or seed')
                require(w not in by_id[r['id']] and set(r['arms'])==set(METHODS),'duplicate seed or missing arm')
                for a,x in r['arms'].items():
                    require(0<=x['main']<=x['tokens']<=4096,'token cap')
                arms=r['arms']
                # Standalone decisions have one recorded publication index. For the
                # synchronized group, reconstruct the four answers directly from scores.
                scores={}
                for a in METHODS:
                    if a=='joint':continue
                    ev=arms[a]['events']
                    mapped={'rank':3,'lite':2,'select':1}.get(a,0)
                    transformed=[dict(e,d=[e['d'][0]]*4) for e in ev]
                    scores[a]=integrate(transformed,mapped)
                ev=arms['joint']['events']
                for pos,a in enumerate(('grid','select','lite','rank')):
                    scores['same_'+a]=integrate(ev,pos)
                by_id[r['id']][w]=(scores,r['kind'])
    require(len(raw['packs'])==24 and len(by_id)==n,'incomplete confirmation set')
    require(all(set(v)=={0,1,2} for v in by_id.values()),'missing seed')
    require(all(c==Counter(METHODS) for c in positions.values()),'unbalanced order')
    for tag in ('all','int','frac'):
        pts=[sc for rows in by_id.values() for sc,kind in rows.values() if tag in ('all',kind)]
        require(len(pts)==(3*n if tag=='all' else 3*n//2),'wrong sample size')
        published=expected['results']['panels'][tag]
        avg={}
        for a in pts[0]:
            auc,cov,hits,answers=[math.fsum(r[a][i] for r in pts) for i in range(4)]
            avg[a]=auc/len(pts)
            v=published['metrics'][a]
            require(abs(avg[a]-v['auc'])<1e-11 and abs(cov/len(pts)-v['coverage'])<1e-11,'AUC or coverage '+a)
            require((hits,answers)==(v['final'],v['delivered']),'terminal counts '+a)
            if tag=='all' and a in METHODS:
                require(v['tokens']==costs[a] and v['shots']==shots[a],'token or snapshot report')
        for a,b,k in [('rank','grid','rank-grid'),('rank','select','rank-select'),
                      ('same_rank','same_select','joint_rank-select'),('same_rank','same_grid','joint_rank-grid')]:
            y=100*(avg[a]-avg[b])
            require(abs(y-published['effects'][k]['pp'])<1e-9,'effect mismatch')
            print(f'{s:4} {tag:4} {k:20} {y:+.6f} pp')
    return len(by_id)

if __name__=='__main__':
    verify_files()
    doc=read(ROOT/'confirm.json')
    refs=read(ROOT/'manifest.json')['splits']['confirm']['order']
    require(len(refs)==1920,'unexpected protocol')
    for tag in SOURCES:
        recount(tag,read(ROOT/f'confirm-{tag}.json.gz'),doc['models'][tag],refs)
    print('PASS standalone recount')
