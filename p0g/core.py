"""Frozen live policy for Qwen3 thinking. No reference answers."""
from p0f.core import DIES,checksum,verified,sealed,get,save,template,digest,closed,Path,TIMES
import random,re,math,time,os
G=Path('runs/p0g')
DEV=G/'dev'
DATA=G/'official'
OPEN,CLOSE=151667,151668
SHORT=32
CUES=((271,59,79075,90),(CLOSE,271,59,79075,90))
PLAN={'direct':(), 'short':(0,), 'once':(0,), 'mid':(0,28), 'progress':(0,12,28,48),
      'dense':tuple(range(0,64,8)), 'stale':(0,12,28,48)}
for t in (16,32,64):
    PLAN['known'+str(t)]=(t-3.5,)
    PLAN['cal'+str(t)]=(0,t-1.5)
for a in ('once','progress'):PLAN['cut_'+a]=PLAN[a]
TEST=('progress','cal16','known16','stale','cut_once','cut_progress')
def budget(a):
    if a.startswith(('cal','known')):return int(a[-2:])
    return 64
def cap(a):return 2048-(SHORT+5)*len(PLAN[a])
def shock(w,d,j):return round(random.Random(39446+w*10000+d*100+j).uniform(2,64),6)
def arms(w,d,j):
    a=list(PLAN)
    random.Random(85207+w*100+j).shuffle(a)
    i=((d-8)//2+2*w+j)%len(a)
    seq=a[i:]+a[:i]
    return seq[::-1] if d%2 else seq
def suffix(text):
    return list(CUES[int(text.rfind('<think>')>text.rfind('</think>'))])
def visible(text):
    # Omit the *entire* reasoning trace, including any draft answer inside it.
    tail=text.rsplit('</think>',1)[-1]
    return '' if '<think>' in tail else tail
def value(s):
    if not s or r'\boxed' in s or '<think>' in s or '</think>' in s:return None
    return s.strip() or None
def short_answer(s):
    b=closed(s)
    return value(b[:-1]) if b else None
def natural_answer(s):
    _,sep,t=visible(s).rpartition(r'\boxed')
    t=t.lstrip()
    return short_answer(t[1:]) if sep and t.startswith('{') else None
def groups(rows):
    ids=[k for k,r in rows.items() if r['finish']=='length' and r['parsed'] is None]
    n=math.ceil(len(ids)/40)
    return [{k:rows[k] for k in ids[i::n]} for i in range(n)]
def panel(qs,w,d):
    return [dict(x,seed=51000000+i*100+w*30) for i,x in enumerate(qs) if (i-3*w)%8==d-8]
def folder(w,d):return (DEV if w<0 else DATA/f'w{w}')/str(d)
def status(d,w,phase,**kw):
    info=dict(phase=phase,die=d,seed=w,at=time.time(),pid=os.getpid(),**kw)
    save(G/f'die{d}.json',info)
    print(time.strftime('%FT%T'),info,flush=True)
