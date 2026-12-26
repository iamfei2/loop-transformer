"""One device per engine. Recheck cached input and seal every completed cell."""
import os,sys,time,traceback
from p0f.sample import sample,Service
from p0f.stream import Session,run_arm
from p0f.core import *
from p0f.check import validate,initial_block

def cutoff():
    return time.time()>=float(os.environ['P0F_END'])-185 or (F/'PAUSE').exists()
def smoke(svc,d):
    # Test issuing short branches against still-live continuations without changing their prompts.
    s='Continue listing the next 500 prime numbers, comma separated. 2, 3, 5, 7, 11, 13, 17, 19, '
    p=list(svc.tok.encode(s*7,add_special_tokens=False))
    b={str(i):dict(prompt=p,tokens=p[-40:],seed=5000+i*30) for i in range(3)}
    z=Session(svc,'progress',b).run(3.,marks=(0,.75,1.65))
    assert len(z['marks'])>=2 and max(z['busy'])>len(b),z['marks']
    assert any(r['index']>0 and r['prefix_n']>0 and r['cached']>0 for r in z['requests'].values())
    assert all(t[0]<=3 for t in z['events']) and not svc.e.has_unfinished_requests()
    print('concurrent smoke',max(z['busy']),len(z['requests']),len(z['events']),flush=True)
    svc.reset()
    return z

def run(d):
    qs=get(F/'questions.json')
    progress(d,'load')
    svc=Service()
    progress(d,'smoke')
    z=smoke(svc,d)
    p=F/f'live-smoke-{d}.json'
    if not verified(p):sealed(p,z)
    for w in range(18):
        r=folder(w,d)
        if cutoff():break
        if verified(r/'complete.json'):
            summary=get(r/'complete.json')
            assert summary['block']==w and summary['die']==d
            assert all(verified(r/p) for p in summary['files'])
            continue
        sample(svc,qs,w,d)
        data=initial_block(w,d,qs,lambda name:get(r/name))
        batches=groups(data)
        files=['initial0.json','initial1.json']
        n=sum(map(len,batches))
        for j,g in enumerate(batches):
            for a in arms(w,d,j):
                name=f'{j}-{a}.json';p=r/name
                files.append(name)
                if verified(p):
                    validate(get(p),g,w,d,j,a)
                    continue
                if cutoff():
                    progress(d,'PAUSED',block=w,chunk=j,arm=a);return
                progress(d,'timed',block=w,chunk=j,chunks=len(batches),arm=a,eligible=n,n=len(g))
                out=run_arm(svc,w,d,j,a,g)
                sealed(p,out)
                stats=validate(out,g,w,d,j,a)
                print('validated',w,j,a,stats,round(out['seconds'],3),flush=True)
        sealed(r/'complete.json',dict(block=w,die=d,trigger=n,chunks=len(batches),files=files,t=time.time()))
        progress(d,'verified',block=w,n=n)
    svc.reset()
    progress(d,'COMPLETE' if verified(folder(17,d)/'complete.json') else 'PAUSED')
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']
    try:run(d)
    except BaseException:
        progress(d,'ERROR',trace=traceback.format_exc()[-1500:])
        raise
