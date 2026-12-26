"""Frozen initial sampling. All paths paired on exact, archived prompt tokens."""
import os,time,traceback
from p0f.core import *
from p0e.worker import Service
def sample(svc,qs,w,d):
    batch=items(qs,w,d);root=folder(w,d)
    root.mkdir(parents=True,exist_ok=True)
    assert len(batch)==192
    for i in (0,1):
        p=root/f'initial{i}.json'
        if verified(p):continue
        progress(d,'initial',block=w,part=i)
        svc.reset()
        xs=batch[i*96:(i+1)*96]
        prompts=[]
        for x in xs:
            assert set(x)=={'id','source','domain','q','seed'}
            s=svc.tok.apply_chat_template(template(x['q']),tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=list(svc.tok.encode(s,add_special_tokens=False))
            assert len(ids)<=310
            prompts.append(dict(prompt_token_ids=ids))
        params=[svc.P(temperature=.7,top_p=.8,top_k=20,max_tokens=2048,seed=x['seed']) for x in xs]
        start=time.perf_counter()
        results=svc.llm.generate(prompts,params,use_tqdm=False)
        svc.sync()
        dt=time.perf_counter()-start
        rows={}
        for x,prompt,res in zip(xs,prompts,results,strict=True):
            v=res.outputs[0];seq=list(v.token_ids);text=svc.read(seq)
            assert list(res.prompt_token_ids)==prompt['prompt_token_ids']
            assert 0<len(seq)<=2048 and v.finish_reason in ('stop','length')
            if v.finish_reason=='length':assert len(seq)==2048
            rows[x['id']]=dict(prompt=prompt['prompt_token_ids'],seed=x['seed'],tokens=seq,
                text=text,finish=v.finish_reason,parsed=grade(text),cached=res.num_cached_tokens)
        sealed(p,dict(block=w,part=i,die=d,seconds=dt,peak=svc.memory(),t=time.time(),rows=rows))
    return initial(root)

def bootstrap(d):
    progress(d,'bootstrap')
    svc=Service()
    svc.reset()
    p=svc.tok.apply_chat_template(template('Compute 19 + 23.'),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    out=svc.llm.generate([p],svc.P(temperature=0,max_tokens=160),use_tqdm=False)[0].outputs[0].text
    assert grade(out)=='42'
    path=F/f'preflight-{d}.json'
    if not verified(path):sealed(path,dict(answer=out,die=d,smoke=svc.smoke()))
    b=sample(svc,get(F/'questions.json'),0,d)
    svc.reset()
    progress(d,'READY',block=0,n=sum(map(len,groups(b))))
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']
    try:bootstrap(d)
    except BaseException:
        progress(d,'ERROR',trace=traceback.format_exc()[-1000:])
        raise
