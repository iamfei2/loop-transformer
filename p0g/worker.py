"""No label or solution files are opened in an inference process."""
import sys,traceback
from p0g.core import *
from p0g.stream import run_arm
from p0g.check import validate,initial_check
from p0e.worker import Service

def sample(svc,qs,w,d,i):
    svc.reset()
    prompts=[];params=[]
    for x in qs:
        assert set(x)=={'id','q','source','seed'}
        s=svc.tok.apply_chat_template(template(x['q']),tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert s.endswith('<|im_start|>assistant\n')
        ids=list(svc.tok.encode(s,add_special_tokens=False))
        assert len(ids)<=4096
        prompts.append(dict(prompt_token_ids=ids))
        params.append(svc.P(temperature=.6,top_p=.95,top_k=20,max_tokens=2048,seed=x['seed']))
    start=time.perf_counter()
    out=svc.llm.generate(prompts,params,use_tqdm=False)
    svc.sync();dt=time.perf_counter()-start
    rows={}
    for x,p,v in zip(qs,prompts,out,strict=True):
        ids=list(v.outputs[0].token_ids)
        assert list(v.prompt_token_ids)==p['prompt_token_ids']
        txt=svc.read(ids)
        rows[x['id']]=dict(prompt=p['prompt_token_ids'],seed=x['seed'],tokens=ids,text=txt,
          finish=v.outputs[0].finish_reason,parsed=natural_answer(txt),cached=v.num_cached_tokens)
    return dict(rows=rows,die=d,block=w,part=i,seconds=dt,peak=svc.memory(),t=time.time())

def dev_questions(d):
    train=get(Path('runs/p0f/questions.json'))[d-8:64:8]
    return [dict(q=x['q'],source=x['source'],id=x['id'],seed=45780000+i*100+d) for i,x in enumerate(train)]

def run(d,dev):
    qs=None if dev else get(DATA/'questions.json')
    status(d,-1 if dev else 0,'loading')
    svc=Service()
    for w in ([-1] if dev else range(3)):
        root=folder(w,d)
        root.mkdir(exist_ok=True,parents=True)
        if verified(root/'complete.json'):
            assert all(verified(root/k) for k in get(root/'complete.json')['files'])
            continue
        batch=dev_questions(d) if dev else panel(qs,w,d)
        rows={};files=[]
        for i,start in enumerate(range(0,len(batch),48)):
            p=root/f'initial{i}.json'
            if (G/'PAUSE').exists():status(d,w,'PAUSED');return
            part=batch[start:start+48]
            status(d,w,'initial',part=i,n=len(part))
            if not verified(p):sealed(p,sample(svc,part,w,d,i))
            z=get(p)
            initial_check(z,part,w,d,i)
            files.append(p.name);rows.update(z['rows'])
        chunks=groups(rows)
        if dev:
            assert chunks and any(OPEN in x['tokens'] and CLOSE not in x['tokens'] for x in chunks[0].values())
        for j,b in enumerate(chunks):
            for a in (TEST if dev else arms(w,d,j)):
                p=root/f'{j}-{a}.json'
                files.append(p.name)
                if (G/'PAUSE').exists():status(d,w,'PAUSED');return
                status(d,w,'timed',chunk=j,chunks=len(chunks),arm=a,n=len(b))
                if not verified(p):sealed(p,run_arm(svc,w,d,j,a,b))
                z=get(p)
                print('validated',a,validate(z,b,w,d,j,a),round(z['seconds'],3),flush=True)
                if dev and a=='progress':
                    assert len(z['marks'])>=2 and max(z['busy'])>len(b)
                    assert any(x['index']>0 and x['prefix_n'] and x['cached'] for x in z['requests'].values())
                    assert z['events']
        sealed(root/'complete.json',dict(block=w,die=d,n=len(rows),chunks=len(chunks),
           trigger=sum(map(len,chunks)),files=files,t=time.time()))
    svc.reset()
    status(d,w,'DEV_PASS' if dev else 'COMPLETE')
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES'] and sys.argv[1] in ('dev','official')
    try:run(d,sys.argv[1]=='dev')
    except BaseException:
        status(d,-1,'ERROR',trace=traceback.format_exc()[-1300:])
        raise
