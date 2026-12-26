"""Qwen3 inference only. This module does not read the evaluation key."""
import os,time,traceback
from pathlib import Path
from followup.design import dump,load,ROOT,design,DIES,BATCHES
from engine import setup
now=time.perf_counter
d=int(os.environ['NPU_DIES'])
assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']
dest=ROOT/str(d)
dest.mkdir(exist_ok=True)
def status(phase,**info):
    print(time.strftime('%FT%T'),phase,info,flush=True)
    dump(dest/'status.json',dict(phase=phase,info=info,t=time.time(),pid=os.getpid()))
def run():
    status('loading')
    llm,P=setup()
    import torch
    from vllm.sampling_params import RequestOutputKind
    tok=llm.get_tokenizer()
    engine=llm.llm_engine
    def prompt(q):
        msg=q+r' Solve the problem and present the final answer in \boxed{}.'
        return tok.encode(tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                          add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)
    def reset():
        assert not engine.has_unfinished_requests()
        assert engine.reset_prefix_cache() is not False
        torch.npu.synchronize()
    prompts=[prompt(q) for q in load(ROOT/'calib.json')]
    pool=[(p+prompts[(i+17)%200]+prompts[(i+7)%200]+prompts[(i+1)%200]+p*8)[:256] for i,p in enumerate(prompts)]
    assert len(set(tuple(p[:128]) for p in pool))==200 and min(map(len,pool))==256
    def trial(key,a):
        b,k,L=a['b'],a['k'],a['length']
        reset()
        live={}
        def request(req_id,ids,n,num):
            engine.add_request(req_id,dict(prompt_token_ids=ids[:L]),P(n=n,max_tokens=num,ignore_eos=True,
                temperature=.7,seed=3000,detokenize=False,output_kind=RequestOutputKind.DELTA))
        def step():
            outputs=engine.step()
            t=now()
            for res in outputs:
                rec=live.setdefault(res.request_id,[0,t,None,res.num_cached_tokens])
                rec[0]+=sum(len(s.token_ids) for s in res.outputs)
                if res.finished:rec[2]=t
        bg=[key+'b'+str(j) for j in range(b)]
        start=now()
        for j,rx in enumerate(bg):request(rx,pool[j],1,64)
        while len(live)<b or min(x[0] for x in live.values())<8:step()
        before=[live[rx][0] for rx in bg]
        assert min(before)==8 and max(before)<32
        inj=now()
        injected=[]
        if k:
            for j in range(1 if a['group'] else k):
                p=pool[150+j] if L==64 else pool[0 if a['warm'] else 150]
                rid=key+'i'+str(j)
                injected.append(rid)
                request(rid,p,k if a['group'] else 1,32)
        while engine.has_unfinished_requests():step()
        torch.npu.synchronize()
        end=now()
        assert all(live[x][0]==64 for x in bg)
        assert all(live[x][0]==(k if a['group'] else 1)*32 for x in injected)
        assert set(live)==set(bg+injected)
        assert all(live[x][3]==0 for x in bg)
        return dict(**a,die=d,before=before,total=end-start,seconds=end-inj,
                    bg_end=[live[x][2]-inj for x in bg],inj_end=[live[x][2]-inj for x in injected],
                    ttft=[live[x][1]-inj for x in injected],cached=[live[x][3] for x in injected],
                    peak_bytes=torch.npu.max_memory_allocated(),timestamp=time.time())
    trials=design(d)
    assert trials==load(ROOT/'schedule.json')[str(d)]
    if not all((dest/f'c{i:03}.json').exists() for i in range(len(trials))):
        status('warmup')
        for i,cond in enumerate([dict(length=64,b=8,k=1,warm=False,group=False),
                                  dict(length=256,b=8,k=4,warm=True,group=True)]):
            r=trial('warm'+str(i),cond)
            assert r['cached']==[i*128]
        for idx in range(0,len(trials),6):
            paths=[dest/f'c{j:03}.json' for j in range(idx,idx+6)]
            if all(f.exists() for f in paths):continue
            block=[]
            for j in range(idx,idx+6):
                status('E2b',cell=j+1)
                block.append(trial(f'c{j:03}',trials[j]))
            assert all(r['before']==block[0]['before'] for r in block)
            for path,r in zip(paths,block):
                if not path.exists():dump(path,r)
    items=load(ROOT/'hard.json')[d-8::8]
    for idx in range(BATCHES):
        target=dest/f'h{idx}.json'
        if target.exists():continue
        status('hard',batch=idx+1)
        rows=items[idx*8:(idx+1)*8]
        reset()
        prompts=[dict(prompt_token_ids=prompt(r['q'])) for r in rows]
        seeds=[3012000+10000*d+idx*1000+j*80 for j in range(len(rows))]
        args=[P(n=8,max_tokens=2048,temperature=.7,top_k=20,top_p=.8,seed=seed) for seed in seeds]
        t=now()
        result=llm.generate(prompts,args,use_tqdm=False)
        torch.npu.synchronize()
        secs=now()-t
        records=[]
        for r,seed,p,z in zip(rows,seeds,prompts,result,strict=True):
            assert z.finished and list(z.prompt_token_ids)==p['prompt_token_ids']
            out=sorted(z.outputs,key=lambda s:s.index)
            assert [s.index for s in out]==list(range(8))
            samples=[dict(index=s.index,text=s.text,tokens=list(s.token_ids),length=len(s.token_ids),
                          finish=s.finish_reason) for s in out]
            assert all(0<s['length']<=2048 and s['finish'] in ['stop','length'] for s in samples)
            records.append(dict(id=r['id'],seed=seed,prompt=len(z.prompt_token_ids),samples=samples))
        dump(target,dict(die=d,records=records,seconds=secs,timestamp=time.time(),
                         peak_bytes=torch.npu.max_memory_allocated()))
    status('COMPLETE')
if __name__=='__main__':
    try:run()
    except BaseException:
        status('ERROR',trace=traceback.format_exc()[-500:])
        raise
