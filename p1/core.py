"""P1 frozen conditions. No reference answers in this module."""
import os,math,random,time,json
from pathlib import Path
from functools import lru_cache
from tokenizers import Tokenizer
from p0g.core import (template,digest,closed,natural_answer,short_answer,save,get,sealed,verified,
                      checksum,DIES,DATA,G,SHORT,folder as oldfolder)
from p1.weights import ROOT as R1
R=Path('runs/p1')
RAW=R/'raw'
QW=Path('inputs/Qwen3-8B')
PLAN={
'e2e':{'direct':(), 'once':(16,), 'progress':(16,32,64,96), 'stale':(16,32,64,96)},
'long':{'once':(0,), 'progress':(0,12,28,56,112,200),'stale':(0,12,28,56,112,200)},
'r1':{'direct':(), 'short':(0,), 'once':(0,), 'mid':(0,28),'progress':(0,12,28,48),
      'stale':(0,12,28,48),'cal64':(0,62.5),'cut_once':(0,), 'cut_progress':(0,12,28,48)}}
WINDOW={'e2e':128,'long':256,'r1':64}
CAP={'e2e':4096,'long':8192,'r1':2048}
SIZE={'e2e':24,'long':16,'r1':40}
def arms(s,w,d,j):
    a=list(PLAN[s])
    random.Random(92841+w*100+j).shuffle(a)
    i=((d-8)//2+2*w+j)%len(a)
    seq=a[i:]+a[:i]
    return seq[::-1] if d%2 else seq
def budget(s,a,w,d,j):
    if a.startswith('cut_'):return round(random.Random(78512+w*10000+d*100+j).uniform(2,64),6)
    return WINDOW[s]
def cap(s,a):return CAP[s]-37*len(PLAN[s][a])
def model(s):return R1 if s=='r1' else QW
@lru_cache(maxsize=2)
def tok(s):return Tokenizer.from_file(str(model(s)/'tokenizer.json'))
def encode(s,text):return tok(s).encode(text,add_special_tokens=False).ids
def decode(s,ids):return tok(s).decode(ids,skip_special_tokens=True)
def pre(s):return '<think>\n' if s=='r1' else ''
def prompt(s,q):
    text=template(q)[0]['content']
    if s=='r1':return '<｜begin▁of▁sentence｜><｜User｜>'+text+'<｜Assistant｜><think>\n'
    return '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'
def cue(s,text):
    text=pre(s)+text
    return encode(s,('</think>' if text.rfind('<think>')>text.rfind('</think>') else '')+'\n\n'+r'\boxed{')
def panel(s,w,d):
    if w<0:
        train=get(Path('runs/p0f/questions.json'))[d-8:64:8]
        return [dict(q=x['q'],source=x['source'],id=x['id'],seed=45780000+i*100+d) for i,x in enumerate(train)]
    qs=get(DATA/'questions.json')
    rows=[dict(x,seed=51000000+i*100+w*30) for i,x in enumerate(qs) if s=='r1' or x['source']!='olympiadbench']
    assert len(rows)==(996 if s=='r1' else 322)
    return rows[(d-8+3*w)%8::8]
def folder(s,w,d):return RAW/s/f'w{w}'/str(d)
def groups(s,rows):
    ids=[k for k,v in rows.items() if s=='e2e' or (v['finish']=='length' and v['parsed'] is None)]
    n=math.ceil(len(ids)/SIZE[s])
    return [{k:rows[k] for k in ids[i::n]} for i in range(n)]
def inherited(batch,w,d):
    wanted={x['id'] for x in batch};rows={}
    for old in ([d] if w<0 else DIES):
        for p in sorted(oldfolder(w,old).glob('initial*.json')):
            assert verified(p)
            for k,v in get(p)['rows'].items():
                if k in wanted:
                    assert k not in rows
                    rows[k]=v
    assert set(rows)==wanted
    return {x['id']:rows[x['id']] for x in batch}
def status(s,d,w,phase,**kw):
    info=dict(stage=s,phase=phase,die=d,seed=w,at=time.time(),pid=os.getpid(),**kw)
    save(R/f'die{d}.json',info)
    print(time.strftime('%FT%T'),info,flush=True)
