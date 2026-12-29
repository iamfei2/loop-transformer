"""Timed trials see only the question, ID and preassigned random seed."""
from p1.core import (get,save,verified,sealed,checksum,encode,decode,pre,cue,prompt,tok,
                     DIES,SHORT,Path,R1,QW,model)
from p2b3.core import groups,MODELS,GRID,LIMIT,MAX_TOKENS
import os,time,random,json,math
R=Path('runs/p2b4')
RAW=R/'raw'
STATE=Path('.runtime/p2b4')
ROUNDS=dict(calib=3,smoke=1,confirm=3)
ARMS=('grid','repeat','select','fallback','guard7','joint','rank','lite')
MARKS={a:GRID for a in (*ARMS,'confidence')}
def cap(a):return MAX_TOKENS-37*len(MARKS[a])
def schedule(s,part):
    assert s in MODELS and part in ROUNDS
    return dict(calib=['confidence'],smoke=['joint'],confirm=list(ARMS))[part]
def order(arms,w,d,j):
    # Balanced Williams sequences. Each strategy is first once across the 8 workers.
    if len(arms)==1:return list(arms)
    assert tuple(arms)==ARMS and d in DIES
    x=list(arms)
    rng=random.Random(480112+w*1000+j)
    rng.shuffle(x)
    rot=(d-8+3*j+5*w)%8
    return [x[(k+rot)%8] for k in (0,1,7,2,6,3,5,4)]
def questions(part):
    path=STATE/f'{part}-questions.json'
    meta=get(R/'manifest.json')['splits'][part]
    assert checksum(path)==meta['sha256']['questions']
    vals=get(path)
    assert [r['id'] for r in vals]==[x[0] for x in meta['order']]
    assert all(set(r)=={'id','q'} for r in vals)
    return vals
def panel(part,w,d):
    assert 0<=w<ROUNDS[part] and d in DIES
    if part=='smoke':
        a=get(Path('runs/p0f/questions.json'))[:32]
        xs=[dict(id=x['id'],q=x['q']) for x in a]+questions('calib')[:32]
    else:xs=questions(part)
    start=91000000+list(ROUNDS).index(part)*1000000
    return [dict(x,seed=start+i*100+w*30,tokens=[]) for i,x in enumerate(xs) if (i-3*w)%8==d-8]
def folder(s,part,w,d):return RAW/part/s/f'w{w}'/str(d)
def status(s,part,d,w,phase,**kw):
    info=dict(stage=s,part=part,phase=phase,die=d,seed=w,at=time.time(),pid=os.getpid(),**kw)
    save(R/f'die{d}.json',info)
    print(time.strftime('%FT%T'),info,flush=True)
