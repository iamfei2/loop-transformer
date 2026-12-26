"""Eight independent single-die engines. Only questions enter inference."""
import os,time,traceback
from p0d.common import *
from engine import setup

now=time.perf_counter

def status(root,phase,**info):
    save(root/'status.json',dict(phase=phase,t=time.time(),pid=os.getpid(),**info))
    print(time.strftime('%FT%T'),phase,info,flush=True)

def execute(d,root):
    assert str(d)==os.environ['NPU_DIES']==os.environ['ASCEND_RT_VISIBLE_DEVICES']
    status(root,'load')
    llm,P=setup()
    import torch
    from vllm.sampling_params import RequestOutputKind
    e=llm.llm_engine
    tok=llm.get_tokenizer()
    def reset():
        assert not e.has_unfinished_requests()
        assert e.reset_prefix_cache() is not False
        torch.npu.synchronize()
    def encode(q):
        s=tok.apply_chat_template(template(q),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return list(tok.encode(s,add_special_tokens=False))
    def read(ids):return tok.decode(ids,skip_special_tokens=True)
    cue=list(tok.encode(CUE,add_special_tokens=False))
    assert read(cue)==CUE and len(cue)==22
    special=set(tok.all_special_ids)
    items=get(R/'questions.json')[d-8::8]
    assert len(items)==96 and all('answer' not in x and 'y' not in x for x in items)
    prompts={r['id']:encode(r['q']) for r in items}
    seeds={r['id']:r['seed'] for r in items}
    assert max(map(len,prompts.values()))<=310
    def warm(prompts):
        t=now()
        out=llm.generate([dict(prompt_token_ids=p) for p in prompts],P(temperature=0,max_tokens=1),use_tqdm=False)
        torch.npu.synchronize()
        assert len(out)==len(prompts) and all(len(x.outputs[0].token_ids)==1 for x in out)
        return now()-t

    def stream(name,jobs,start,until,smoke=False):
        """Spend server time for admissions, prefill and decode. Cancel remaining live requests."""
        rows={};lookup={}
        for j,(k,ids,cap,seed) in enumerate(jobs):
            assert 0<cap<=2048 and len(ids)+cap<=9216
            req=f'{name}-{j}'
            lookup[req]=k
            params=P(n=1,seed=seed,temperature=.7,top_p=.8,top_k=20,max_tokens=cap,
                     ignore_eos=smoke,detokenize=False,output_kind=RequestOutputKind.DELTA)
            rows[k]=dict(prompt=len(ids),sha=digest(ids),seed=seed,cap=cap,admit=now()-start,
                         tokens=[],cached=None,finish='cancel',first=None,last=None)
            e.add_request(req,dict(prompt_token_ids=ids),params)
        begin=now()-start
        steps=[]
        while e.has_unfinished_requests() and now()-start<until:
            outputs=e.step()
            at=now()-start
            steps.append(round(at,6))
            for res in outputs:
                k=lookup[res.request_id];v=rows[k]
                if v['cached'] is None:v['cached']=res.num_cached_tokens
                for part in res.outputs:
                    if part.token_ids:
                        if v['first'] is None:v['first']=at
                        v['tokens'].extend(part.token_ids)
                        v['last']=at
                    if res.finished:v['finish']=part.finish_reason
            if smoke and min(len(v['tokens']) for v in rows.values())>=3:break
        active=[req for req,k in lookup.items() if rows[k]['finish']=='cancel']
        cancel_start=now()-start
        if active:e.abort_request(active)
        torch.npu.synchronize()
        assert not e.has_unfinished_requests()
        end=now()-start
        for v in rows.values():
            assert v['finish'] in ('cancel','stop','length') and len(v['tokens'])<=v['cap']
            if v['finish']=='length':assert len(v['tokens'])==v['cap']
        return dict(rows=rows,steps=steps,begin=begin,until=until,cancel_start=cancel_start,
                    cancelled=len(active),end=end)

    status(root,'smoke')
    reset()
    sm=llm.generate([dict(prompt_token_ids=encode('Compute 19 + 23.'))],
                     P(temperature=0,max_tokens=160),use_tqdm=False)[0]
    assert grade(sm.outputs[0].text)=='42'
    synthetic=[encode('Give an example of a number divisible by '+str(i)+'.')*6 for i in (17,23)]
    tests=[]
    for cache in (False,True):
        reset()
        if cache:warm(synthetic)
        jobs=[(str(i),p,24,9000+i) for i,p in enumerate(synthetic)]
        z=stream('sm'+str(cache),jobs,now(),30,smoke=True)
        assert z['cancelled']==2
        assert all((v['cached']>0)==cache and len(v['tokens'])>=3 for v in z['rows'].values())
        tests.append(z)
    reset()
    save(root/'smoke.json',dict(die=d,text=sm.outputs[0].text,cue=cue,special=sorted(special),
        device=torch.npu.get_device_name(0),probe=tests))
    if os.environ.get('P0D_SMOKE_ONLY')=='1':status(root,'SMOKED');return

    p=root/'initial.json'
    if not p.exists():
        status(root,'initial')
        reset()
        t=now()
        outputs=llm.generate([dict(prompt_token_ids=q) for q in prompts.values()],
            [P(n=1,temperature=.7,top_p=.8,top_k=20,seed=s,max_tokens=2048) for s in seeds.values()],use_tqdm=False)
        torch.npu.synchronize()
        elapsed=now()-t
        rows={}
        for k,v in zip(prompts,outputs,strict=True):
            ids=list(v.outputs[0].token_ids);finish=v.outputs[0].finish_reason
            assert list(v.prompt_token_ids)==prompts[k] and finish in ('stop','length')
            assert 0<len(ids)<=2048 and (finish=='stop' or len(ids)==2048)
            rows[k]=dict(prompt=prompts[k],seed=seeds[k],tokens=ids,text=read(ids),finish=finish,
                         parsed=grade(read(ids)),cached=v.num_cached_tokens)
        save(p,dict(die=d,rows=rows,seconds=elapsed,peak=torch.npu.max_memory_allocated()))
    base=get(p)['rows']
    assert list(base)==list(prompts) and all(v['prompt']==prompts[k] and v['seed']==seeds[k] for k,v in base.items())
    keys=[k for k,v in base.items() if v['finish']=='length' and grade(read(v['tokens'])) is None]
    assert keys
    hist={k:base[k]['tokens'] for k in keys}
    context={k:prompts[k]+hist[k] for k in keys}
    def trial(cell):
        temp,mode=cell.split('-')
        reset()
        pre=warm(list(context.values())) if temp=='hot' else 0.
        start=now()
        natural={};short={};parts={};early_published=None
        def close(group,tails):
            jobs=[(k,context[k]+tails.get(k,[])+cue,64-len(cue),seeds[k]+2) for k in group]
            parts['short']=stream(cell+'s',jobs,start,CLOCK-GUARD)
            for k,v in parts['short']['rows'].items():
                short[k]=grade(read(hist[k]+tails.get(k,[])+cue+v['tokens']))
        if mode=='early':
            close(keys,{})
            early_published=now()-start
        late=mode in ('rewind','tail')
        jobs=[]
        for k in keys:
            cost=len(cue)+len(parts['short']['rows'][k]['tokens']) if mode=='early' else 64 if late else 0
            jobs.append((k,context[k],2048-cost,seeds[k]+1))
        parts['natural']=stream(cell+'n',jobs,start,CLOCK-RESERVE if late else CLOCK-GUARD)
        for k,v in parts['natural']['rows'].items():
            natural[k]=grade(read(hist[k]+v['tokens']))
        natural_published=now()-start
        if late:
            missing=[k for k in keys if natural[k] is None]
            tails={}
            if mode=='tail':
                for k in missing:
                    ids=parts['natural']['rows'][k]['tokens']
                    tails[k]=ids[:-1] if ids and ids[-1] in special else ids
            close(missing,tails)
        final_t=now()-start
        published={}
        for k in keys:
            a=natural[k] if natural_published<=CLOCK else None
            b=short.get(k) if (early_published if mode=='early' else final_t)<=CLOCK else None
            branch,pred=decide(mode,a,b)
            published[k]=dict(branch=branch,pred=pred)
        for part in parts.values():
            for v in part['rows'].values():v['text']=read(v['tokens'])
        return dict(die=d,cell=cell,seconds=final_t,prewarm=pre,parts=parts,published=published,
                    early_published=early_published,natural_published=natural_published,
                    peak=torch.npu.max_memory_allocated(),t=time.time())
    for i,cell in enumerate(order(d)):
        out=root/(cell+'.json')
        if out.exists():
            assert list(get(out)['published'])==keys
            continue
        status(root,cell,step=i+1,n=len(keys))
        data=trial(cell)
        save(out,data)
    reset()
    status(root,'COMPLETE',n=len(keys))

if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES
    folder=R/str(d)
    folder.mkdir(exist_ok=True)
    try:execute(d,folder)
    except BaseException:
        status(folder,'ERROR',trace=traceback.format_exc()[-800:])
        raise
