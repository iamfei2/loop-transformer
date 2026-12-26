"""Only model prompts and sampled output are read on the device."""
import os,time,traceback
from p0e.core import *
from p0d.worker import status
from engine import setup
def execute(d,root):
    status(root,'load')
    llm,P=setup()
    import torch
    tok=llm.get_tokenizer()
    e=llm.llm_engine
    def reset():
        assert not e.has_unfinished_requests()
        assert e.reset_prefix_cache() is not False
        torch.npu.synchronize()
    def encode(q):
        t=tok.apply_chat_template(template(q),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return list(tok.encode(t,add_special_tokens=False))
    items=get(E/'questions.json')[d-8::8]
    assert len(items)==192 and all(set(x)=={'id','seed','q','source','domain'} for x in items)
    prompts={x['id']:encode(x['q']) for x in items}
    assert max(map(len,prompts.values()))<=310
    status(root,'smoke')
    reset()
    sm=llm.generate([dict(prompt_token_ids=encode('Compute 19 + 23.'))],P(temperature=0,max_tokens=128),use_tqdm=False)[0]
    assert grade(sm.outputs[0].text)=='42'
    save(root/'initial-smoke.json',dict(die=d,answer=sm.outputs[0].text,device=torch.npu.get_device_name(0)))
    for i in (0,1):
        file=root/f'initial{i}.json'
        if file.exists():continue
        batch=items[96*i:96*(i+1)]
        reset()
        status(root,'initial'+str(i))
        start=time.perf_counter()
        z=llm.generate([dict(prompt_token_ids=prompts[x['id']]) for x in batch],
          [P(temperature=.7,top_p=.8,top_k=20,max_tokens=2048,seed=x['seed']) for x in batch],use_tqdm=False)
        torch.npu.synchronize()
        dt=time.perf_counter()-start
        rows={}
        for x,y in zip(batch,z,strict=True):
            k=x['id'];v=y.outputs[0];tokens=list(v.token_ids)
            assert list(y.prompt_token_ids)==prompts[k] and v.finish_reason in ('stop','length')
            assert 0<len(tokens)<=2048 and (v.finish_reason=='stop' or len(tokens)==2048)
            text=tok.decode(tokens,skip_special_tokens=True)
            rows[k]=dict(prompt=prompts[k],seed=x['seed'],tokens=tokens,text=text,finish=v.finish_reason,
                         parsed=grade(text),cached=y.num_cached_tokens)
        save(file,dict(die=d,batch=i,seconds=dt,rows=rows,peak=torch.npu.max_memory_allocated(),t=time.time()))
    reset()
    status(root,'READY')
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES and os.environ['ASCEND_RT_VISIBLE_DEVICES']==str(d)
    root=E/str(d);root.mkdir(exist_ok=True)
    try:execute(d,root)
    except BaseException:
        status(root,'ERROR',trace=traceback.format_exc()[-800:])
        raise
