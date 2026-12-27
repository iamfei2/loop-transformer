"""P2 fixed hardware, data order and schedules. Inference has no label access."""
from p1.core import (get,save,verified,sealed,checksum,encode,decode,pre,cue,prompt,tok,
                     DIES,SHORT,Path,R1,QW,model)
import os,time,random,json,math,itertools
R=Path('runs/p2')
RAW=R/'raw'
STATE=Path('.runtime/p2')
MODELS=('e2e','r1')
ROUNDS=dict(smoke=1,dev=1,confirm=3,collect=2)
GRID=tuple(range(16,128,16))
ONCE={f't{t}':(t,) for t in GRID}
PAIRS={f'p{x}_{y}':(x,y) for x,y in itertools.combinations(GRID,2)}
MARKS=dict(direct=(),progress=(16,32,64,96),uniform=(32,64,96,120),
           stale=(16,32,64,96),grid=GRID,**ONCE,**PAIRS)
LIMIT=128
MAX_TOKENS=4096
def cap(a):return MAX_TOKENS-37*len(MARKS[a])
def schedule(s,part):
    if part=='smoke':return ['grid']
    if part=='dev':return [*ONCE,'grid']
    if part=='collect':return ['grid']
    assert part=='confirm'
    lock=R/'selection.json'
    assert verified(lock)
    c=get(lock)[s]
    assert c['single'] in ONCE and c['pair'] in PAIRS
    return list(dict.fromkeys(['direct','t16','t32','t64',c['single'],c['pair'],'uniform','progress','stale']))
def order(arms,w,d,j):
    a=list(arms)
    random.Random(42139+w*100+j).shuffle(a)
    i=((d-8)//2+2*w+j)%len(a)
    seq=a[i:]+a[:i]
    return seq[::-1] if d%2 else seq
def splits(part):
    return ['train','valid'] if part=='collect' else [part]
def questions(split):
    path=STATE/f'{split}-questions.json'
    meta=get(R/'manifest.json')['splits'][split]
    assert checksum(path)==meta['sha256']['questions']
    rows=get(path)
    assert [r['id'] for r in rows]==[x[0] for x in meta['order']]
    return [dict(r,split=split) for r in rows]
def panel(part,w,d):
    assert 0<=w<ROUNDS[part] and d in DIES
    if part=='smoke':xs=get(Path('runs/p0f/questions.json'))[:64]
    else:xs=[x for k in splits(part) for x in questions(k)]
    start=61000000+list(ROUNDS).index(part)*1000000
    return [dict(x,seed=start+i*100+w*30,tokens=[]) for i,x in enumerate(xs) if (i-3*w)%8==d-8]
def groups(batch):
    n=math.ceil(len(batch)/24)
    return [{x['id']:x for x in batch[i::n]} for i in range(n)]
def folder(s,part,w,d):return RAW/part/s/f'w{w}'/str(d)
def status(s,part,d,w,phase,**kw):
    info=dict(stage=s,part=part,phase=phase,die=d,seed=w,at=time.time(),pid=os.getpid(),**kw)
    save(R/f'die{d}.json',info)
    print(time.strftime('%FT%T'),info,flush=True)
