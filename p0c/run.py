"""Eight single-device replicas. No answer key in the generation path."""
import os,time,traceback,math
from p0c.core import *
from engine import setup
clock=time.perf_counter
def status(folder,phase,**kw):
    x=dict(t=time.time(),pid=os.getpid(),phase=phase,**kw)
    save(folder/'status.json',x)
    print(time.strftime('%FT%T'),phase,kw,flush=True)
def make_prompt(base,prior,cue,arm):
    if arm in ('initial','restart'):return base,2048
    if arm=='early':return base+prior[:1792]+cue,256-len(cue)
    if arm=='continue':return base+prior,2048
    assert arm=='finish'
    return base+prior+cue,2048-len(cue)
def run(d,folder):
    assert str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']==os.environ['NPU_DIES'] and d in DIES
    status(folder,'loading')
    llm,P=setup()
    import torch
    from vllm.sampling_params import RequestOutputKind
    tok=llm.get_tokenizer()
    e=llm.llm_engine
    def encode(q):
        return list(tok.encode(tok.apply_chat_template(template(q),tokenize=False,add_generation_prompt=True,
                                enable_thinking=False),add_special_tokens=False))
    def reset():
        assert not e.has_unfinished_requests()
        assert e.reset_prefix_cache() is not False
        torch.npu.synchronize()
    cue=tok.encode(CUE,add_special_tokens=False)
    assert tok.decode(cue)==CUE and len(cue)<64
    fresh=get(R/'fresh.json')[d-8::8]
    dev=get(R/'dev.json')[d-8::8]
    base={r['id']:encode(r['q']) for r in fresh+dev}
    seeds={r['id']:r['seed'] for r in fresh+dev}
    status(folder,'smoke')
    reset()
    test=encode('Compute 19 + 23.')
    smoke=llm.generate([dict(prompt_token_ids=test)],P(temperature=0,max_tokens=160,logprobs=0),use_tqdm=False)[0].outputs[0]
    assert parse(smoke.text)=='42' and len(smoke.logprobs)==len(smoke.token_ids),smoke.text
    assert all(math.isfinite(a[t].logprob) for a,t in zip(smoke.logprobs,smoke.token_ids))
    save(folder/'smoke.json',dict(die=d,cpus=sorted(os.sched_getaffinity(0)),text=smoke.text,
        cue=cue,device=torch.npu.get_device_name(0),prompt_ids=base,started=time.time()))
    # Same calibration workload on every die. No reference-answer tokens.
    texts=[encode(q) for q in get('runs/p0b/calib.json')[:40]]
    pool=[(p*4)[:64] for p in texts]
    assert len(set(tuple(p) for p in pool))==40 and all(len(p)==64 for p in pool)
    def trial(name,k,steps):
        reset()
        def add(i,limit):
            e.add_request(name+'-'+str(i),dict(prompt_token_ids=pool[i]),P(n=1,max_tokens=limit,
                ignore_eos=True,temperature=.7,seed=60000+i,detokenize=False,output_kind=RequestOutputKind.DELTA))
        counts=[0]*(32+k)
        end=[0.]*(32+k)
        def step():
            out=e.step()
            t=clock()
            for s in out:
                i=int(s.request_id.split('-')[-1])
                counts[i]+=sum(len(c.token_ids) for c in s.outputs)
                if s.finished:end[i]=t
        start=clock()
        for i in range(32):add(i,steps)
        while min(counts[:32])<min(64,steps//2):step()
        before=counts[:32]
        inj=clock()
        for i in range(k):add(32+i,384)
        while e.has_unfinished_requests():step()
        torch.npu.synchronize()
        assert counts==[steps]*32+[384]*k and min(end)>inj
        return dict(k=k,seconds=clock()-start,before=before,bg=[t-inj for t in end[:32]],
                    extra=[t-inj for t in end[32:]],counts=counts)
    if not (folder/'timing.json').exists():
        status(folder,'warmup')
        trial('warm',0,32)
        tests=[]
        for j,k in enumerate([0,8,0]):
            status(folder,'timing',index=j+1)
            tests.append(trial(f't{j}',k,512))
        assert all(t['before']==tests[0]['before'] for t in tests)
        save(folder/'timing.json',tests)
    def generate(arm,items,history):
        path=folder/(arm+'.json')
        if path.exists():
            batch=get(path)
            assert list(batch['rows'])==items
            return batch['rows']
        status(folder,arm,n=len(items))
        prompts=[]; ps=[]
        for key in items:
            ids,limit=make_prompt(base[key],history[key]['tokens'] if key in history else [],cue,arm)
            assert len(ids)+limit<=9216
            prompts.append(dict(prompt_token_ids=ids))
            ps.append(P(n=1,max_tokens=limit,temperature=.7,top_k=20,top_p=.8,
                seed=seeds[key]+(0 if arm=='initial' else 1),logprobs=0))
        reset()
        t=clock()
        out=llm.generate(prompts,ps,use_tqdm=False) if prompts else []
        torch.npu.synchronize()
        seconds=clock()-t
        results={}
        for key,p,s,z in zip(items,prompts,ps,out,strict=True):
            assert z.finished and list(z.prompt_token_ids)==p['prompt_token_ids']
            o=z.outputs[0];ids=list(o.token_ids)
            assert o.finish_reason in ['length','stop'] and 0<len(ids)<=s.max_tokens
            assert o.finish_reason!='length' or len(ids)==s.max_tokens
            logp=[round(float(v[i].logprob),6) for i,v in zip(ids,o.logprobs,strict=True)]
            assert all(math.isfinite(v) for v in logp)
            results[key]=dict(tokens=ids,text=o.text,logp=logp,finish=o.finish_reason,
                seed=s.seed,limit=s.max_tokens,prompt=len(z.prompt_token_ids),cached=z.num_cached_tokens,
                prompt_sha=hashlib.sha256(json.dumps(p['prompt_token_ids']).encode()).hexdigest())
        save(path,dict(die=d,arm=arm,rows=results,seconds=seconds,peak=torch.npu.max_memory_allocated(),t=time.time()))
        return results
    new=generate('initial',[x['id'] for x in fresh],{})
    early=[q for q,s in new.items() if len(s['tokens'])>1792 and parse(tok.decode(s['tokens'][:1792],skip_special_tokens=True)) is None]
    generate('early',early,new)
    past=inherited(d)
    history={**new,**past}
    cases=[r['id'] for r in fresh+dev if history[r['id']]['finish']=='length' and parse(history[r['id']]['text']) is None]
    assert set(past)<=set(cases)
    for arm in order(d):generate(arm,cases,history)
    status(folder,'COMPLETE',eligible=len(cases),early=len(early))
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES
    folder=R/str(d)
    folder.mkdir(exist_ok=True)
    try:run(d,folder)
    except BaseException:
        status(folder,'ERROR',trace=traceback.format_exc()[-460:])
        raise
