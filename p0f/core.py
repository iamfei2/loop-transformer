"""Constants shared by sampling, scheduling and evaluation. No answer lookups."""
from pathlib import Path
import random,math,hashlib,json
from p0e.core import DIES,get,save,template,CUE,closed,parse_short,grade,digest
F=Path('runs/p0f')
B=1536
TIMES=(2,8,16,24,32,48,64)
PLAN={'direct':(), 'short':(0,), 'once':(0,), 'progress':(0,12,28,48),
      'mid':(0,28), 'stale':(0,12,28,48), 'dense':tuple(range(0,64,8)),
      'known16':(12.5,), 'known32':(28.5,), 'known64':(60.5,)}
for prefix in ('cold_','cut_'):
    for base in ('once','progress'):PLAN[prefix+base]=PLAN[base]
def folder(w,d):return F/f'w{w:02d}'/str(d)
def arms(w,d,j):
    a=list(PLAN)
    rng=random.Random(46531+100*w+j)
    rng.shuffle(a)
    n=((d-8)//2+2*w+j)%len(a)
    seq=a[n:]+a[:n]
    return seq[::-1] if d%2 else seq
def shock(w,d,j):
    return round(random.Random(3888063+1000*w+10*d+j).uniform(2,64),6)
def budget(arm):
    return int(arm[5:]) if arm.startswith('known') else 64
def cap(arm):return 2048-38*len(PLAN[arm])
def items(qs,w,d):
    block=w%6; rep=w//6
    start=B*block+(d-8+3*rep)%8
    return [dict(x,seed=x['seed']+rep*30) for x in qs[start:B*(block+1):8]]
def groups(rows):
    trigger=[k for k,v in rows.items() if v['finish']=='length' and v['parsed'] is None]
    n=math.ceil(len(trigger)/52)
    return [{k:rows[k] for k in trigger[i::n]} for i in range(n)]
def initial(root):
    return {k:v for i in (0,1) for k,v in get(root/f'initial{i}.json')['rows'].items()}
def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sealed(p,x):
    assert not p.exists(),p
    assert p.resolve()==Path.cwd()/p
    save(p,x)
    p.with_suffix('.sha').write_text(checksum(p)+'\n')
def verified(p):
    if not p.exists():return False
    assert p.resolve()==Path.cwd()/p
    assert p.with_suffix('.sha').read_text().strip()==checksum(p),p
    return True
def progress(d,phase,**kwargs):
    import os,time
    save(F/f'die{d}.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**kwargs))
    print(time.strftime('%FT%T'),d,phase,kwargs,flush=True)
if __name__=='__main__':
    qs=get(F/'questions.json')
    assert len(qs)==9216 and len(PLAN)==14
    for w in range(18):
        assert len({x['id'] for d in DIES for x in items(qs,w,d)})==B
        for d in DIES:
            assert set(arms(w,d,0))==set(PLAN)
            assert len(items(qs,w,d))==192
        assert sum(arms(w,d,0).index('progress')<arms(w,d,0).index('once') for d in DIES)==4
    print('PASS 18 blocks, 3 paired seeds, 14 paths, 9216 prompts')
