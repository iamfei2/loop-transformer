import os,time,fcntl,subprocess,re
from p0d.common import *
from p0d.clean import S as R
lock=open('.runtime/p0d2-watch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def update():
    states={}
    for d in DIES:
        f=R/str(d)/'status.json'
        s=get(f) if f.exists() else dict(phase='pending')
        if s['phase'] not in ('pending','COMPLETE','ERROR'):
            try:os.kill(s['pid'],0)
            except ProcessLookupError:s['phase']='INTERRUPTED'
        states[d]=s['phase']
    sample={}
    try:
        info=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
        for d in DIES:
            m=re.search(rf'^\|\s*{d//2}\s+Ascend910\S*\s*\|\s*OK\s*\|\s*\S+\s+(\d+)\s+.*\n\|\s*{d%2}\s+{d}\s*\|[^|]*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|',info,re.M)
            if m:sample[d]=dict(temp=int(m[1]),core=int(m[2]),hbm=int(m[3]),phase=states[d])
    except (OSError,subprocess.SubprocessError):pass
    with (R/'devices.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),dies=sample))+'\n')
    return any(v not in ('INTERRUPTED','ERROR','COMPLETE') for v in states.values())
while update():time.sleep(10)
