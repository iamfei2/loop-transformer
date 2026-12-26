"""Exploratory single-die replica. No official split. Results checkpointed by cell."""
import os, json, random, time, itertools, hashlib
from pathlib import Path
from prepare import parse
from engine import setup
clock=time.monotonic
die=int(os.environ['NPU_DIES'])
rank=die-8
root=Path('runs/pilot1')
local=root/str(die)
local.mkdir(parents=True,exist_ok=True)
def save(key,x):
    f=local/(key+'.json')
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False)+'\n')
    tmp.replace(f)
def status(phase,**kw):
    print(time.strftime('%FT%T'),phase,kw,flush=True)
    save('status',dict(phase=phase,time=time.time(),**kw))
def read(split):return json.loads(Path('inputs',split+'.json').read_text())
def run():
    status('loading')
    llm,params=setup()
    from vllm.sampling_params import RequestOutputKind
    import torch
    e=llm.llm_engine
    tok=llm.get_tokenizer()
    def reset():
        assert not e.has_unfinished_requests()
        assert e.reset_prefix_cache() is not False
        torch.npu.synchronize()
    def chat(q,think=False):
        msg=q+r' Solve the problem and present the final answer in \boxed{}.'
        return tok.encode(tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                    add_generation_prompt=True,enable_thinking=think),add_special_tokens=False)
    def gen(rows,n,thinking,seed):
        reset()
        limit=8192 if thinking else 2048
        prompts=[dict(prompt_token_ids=chat(r['q'],thinking)) for r in rows]
        assert max(len(p['prompt_token_ids']) for p in prompts)+limit<=9216
        args=[params(n=n,max_tokens=limit,temperature=.6 if thinking else .7,
             top_k=20,top_p=.95 if thinking else .8,seed=seed+i*79) for i in range(len(rows))]
        t=clock()
        results=llm.generate(prompts,args,use_tqdm=False)
        dur=clock()-t
        records=[]
        assert len(results)==len(rows)
        for r,p,a,result in zip(rows,prompts,args,results):
            assert result.finished and list(result.prompt_token_ids)==p['prompt_token_ids']
            assert sorted(s.index for s in result.outputs)==list(range(n))
            samples=[]
            for s in sorted(result.outputs,key=lambda x:x.index):
                assert 0<len(s.token_ids)<=limit
                pred=parse(s.text)
                samples.append(dict(index=s.index,pred=pred,hit=pred==r['y'],text=s.text,tokens=list(s.token_ids),
                                    length=len(s.token_ids),finish=s.finish_reason))
            records.append(dict(id=r['id'],level=r['level'],seed=a.seed,prompt=len(result.prompt_token_ids),samples=samples))
        return dict(seconds=dur,die=die,n=n,thinking=thinking,records=records,peak_bytes=torch.npu.max_memory_allocated())
    status('E1')
    easy=read('smoke')[rank::8]
    if not (local/'e1.json').exists():
        w=gen([dict(id='sanity',q='Compute 19 + 23.',level=0,y='42')],1,False,712)
        assert w['records'][0]['samples'][0]['hit'],w
        save('sanity',w)
        save('e1',gen(easy,1,False,8000+rank*1000))
    status('E2 warmup')
    calib=read('calib')
    seq=[chat(r['q']) for r in calib]
    # Exact prompt length. Append other TRAIN prompt tokens, no solution tokens.
    pool=[(p+seq[(i+17)%200]+seq[(i+7)%200]+seq[(i+1)%200]+p*8)[:256] for i,p in enumerate(seq)]
    assert min(map(len,pool))==256 and len(set(tuple(p[:128]) for p in pool))==200
    counter=itertools.count()
    def trial(b,k,shared):
        reset()
        rid=str(next(counter))
        def add(key,ids,n,length):
            e.add_request(key,dict(prompt_token_ids=ids),params(n=n,max_tokens=length,
                ignore_eos=True,temperature=.7,seed=3000,detokenize=False,
                output_kind=RequestOutputKind.DELTA))
        active={}
        t0=clock()
        for i in range(b):add(rid+'b'+str(i),pool[i],1,64)
        def step():
            outs=e.step()
            now=clock()
            for res in outs:
                key=res.request_id
                if key not in active:active[key]=[0,now,None,res.num_cached_tokens]
                active[key][0]+=sum(len(s.token_ids) for s in res.outputs)
                if res.finished:active[key][2]=now
        bg=[rid+'b'+str(i) for i in range(b)]
        while len(active)<b or min(x[0] for x in active.values())<8:step()
        before=[active[x][0] for x in bg]
        assert max(before)<45
        inj=clock()
        if k:
            if shared:add(rid+'i0',pool[0],k,32)
            else:
                for j in range(k):add(rid+'i'+str(j),pool[150+j],1,32)
        while e.has_unfinished_requests():step()
        torch.npu.synchronize()
        finish=clock()
        added=[v for key,v in active.items() if key.startswith(rid+'i')]
        assert all(active[x][0]==64 for x in bg) and sum(x[0] for x in added)==32*k
        assert all(x[2] is not None for x in active.values())
        return dict(die=die,b=b,k=k,shared=shared,total=finish-t0,before=before,
            bg_end=[active[x][2]-inj for x in bg],ttft=[v[1]-inj for v in added],
            inj_end=[v[2]-inj for v in added],cached=[v[3] for v in added],
            seconds=finish-inj,peak_bytes=torch.npu.max_memory_allocated())
    trial(8,2,True)
    trial(8,2,False)
    rng=random.Random(701+rank)
    cells=[(b,k,s) for b in [8,16,32,64,128] for k in [0,1,2,4,8] for s in ([False,True] if k else [False])]
    rng.shuffle(cells)
    for i,(b,k,s) in enumerate(cells):
        key=f'e2_{b}_{k}_{int(s)}'
        if (local/(key+'.json')).exists():continue
        status('E2',i=i+1,b=b,k=k,shared=s)
        save(key,trial(b,k,s))
    if not (local/'long.json').exists():
        status('E1 thinking')
        save('long',gen(easy[:1],1,True,17000+rank))
    for split in ['calib','pilot']:
        rows=read(split)[rank::8]
        for i in range(0,len(rows),2):
            key=f'{split}_{i:02}'
            if (local/(key+'.json')).exists():continue
            status('E3 '+split,completed=i,total=len(rows))
            save(key,gen(rows[i:i+2],32,False,(100000 if split=='calib' else 200000)+rank*10000+i*100))
    status('COMPLETE')
if __name__=='__main__':
    try:run()
    except BaseException as ex:
        status('ERROR',error=repr(ex)[:500])
        raise
