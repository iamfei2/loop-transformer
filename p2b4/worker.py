"""One independent TP=1 worker. Validate all timed arms before sealing the shard."""
from p2b4.core import *
from p1.worker import Service
import traceback,sys

def smoke_gate(z,b):
    assert len(z['marks'])>=2 and max(z['busy'])>len(b) and z['events']
    assert any(x['index']>0 and x['prefix_n'] and x['cached'] for x in z['requests'].values())

def run(s,part,d):
    if part=='calib':
        from p2b3.stream import run_arm
        from p2b3.check import validate
    else:
        from p2b4.stream import run_arm
        from p2b4.check import validate
    arms=schedule(s,part)
    svc=None
    for w in range(ROUNDS[part]):
        root=folder(s,part,w,d)
        assert root.resolve()==Path.cwd()/root
        root.mkdir(exist_ok=True,parents=True)
        if verified(root/'complete.json'):
            assert all(verified(root/f) for f in get(root/'complete.json')['files'])
            continue
        if svc is None:
            status(s,part,d,w,'load')
            svc=Service(s)
        batch=panel(part,w,d)
        chunks=groups(batch)
        files=[]
        for j,b in enumerate(chunks):
            for a in order(arms,w,d,j):
                p=root/f'{j}-{a}.json'
                files.append(p.name)
                if (R/'PAUSE').exists():status(s,part,d,w,'PAUSED');return
                status(s,part,d,w,'timed',chunk=j,chunks=len(chunks),arm=a,n=len(b))
                if not verified(p):
                    z=run_arm(svc,s,w,d,j,a,b)
                    sealed(p,z)
                assert verified(p)
                z=get(p)
                stats=validate(s,z,b,w,d,j,a)
                if part in ('calib','smoke'):smoke_gate(z,b)
                print('validated',a,stats['tokens'],stats['events'],round(z['seconds'],3),flush=True)
        sealed(root/'complete.json',dict(stage=s,part=part,block=w,die=d,n=len(batch),files=files,t=time.time()))
    if svc is not None:svc.reset()
    status(s,part,d,w,'COMPLETE')
if __name__=='__main__':
    d=int(os.environ['NPU_DIES']);s,part=sys.argv[1:]
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES'] and part in ROUNDS and s in MODELS
    try:run(s,part,d)
    except BaseException:
        status(s,part,d,-1,'ERROR',trace=traceback.format_exc()[-1300:])
        raise
