"""P0-C2. Fresh disjoint replication, without changing the frozen P0-C runner."""
import math,os,time,random,traceback
from p0c.core import R,DIES,CUE,get,save,sha,norm,parse,template
from p0c.run import status
S=R.parent/'p0c2'
def make_holdout():
    import pyarrow.parquet as pq
    import re
    excluded=set()
    old_ids=set()
    for path in ['inputs/calib.json','inputs/pilot.json','inputs/smoke.json','inputs/source.json','runs/p0b/hard.json']:
        for x in get(path):
            excluded.add(norm(x.get('q',x.get('raw_question'))))
            old_ids.add(x.get('orig_id',x['id']).replace('/',''))
    manifest=get('inputs/math/manifest.json')
    assert manifest['split']=='train'
    pool={}
    for name,v in sorted(manifest['files'].items()):
        p=R.parents[1]/'inputs/math'/(name+'.parquet')
        assert sha(p)==v['sha256'] and '/train-' in v['url']
        for i,x in enumerate(pq.read_table(p).to_pylist()):
            q=x['problem'].strip()
            y=parse(x['solution'])
            if x['level']!='Level 5' or norm(q) in excluded or name+str(i) in old_ids:continue
            if y is None or x['solution'].count('\\boxed')!=1 or len(q)>650 or '[asy]' in q:continue
            if re.search('separated by commas|comma-separated',q,re.I):continue
            excluded.add(norm(q))
            pool[f'{name}/{i}']=(q,y)
    assert len(pool)==get(R/'eligible.json')
    for x in get(R/'fresh.json'):
        assert pool.pop(x['id'])[0]==x['q']
    ids=list(pool)
    random.Random(825173).shuffle(ids)
    assert len(ids)==326
    return [dict(id=k,q=pool[k][0],seed=9430000+10*i) for i,k in enumerate(ids)],{k:pool[k][1] for k in ids}
def prep():
    S.mkdir(exist_ok=True)
    for name,x in zip(('fresh','labels'),make_holdout(),strict=True):
        p=S/(name+'.json')
        if p.exists():assert get(p)==x
        else:save(p,x)
        print(name,len(x),sha(p))
def run(d):
    import hashlib,json,torch,torch_npu
    from engine import setup
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES']==os.environ['NPU_DIES']
    dest=S/str(d)
    dest.mkdir(exist_ok=True)
    status(dest,'loading')
    llm,P=setup()
    tok=llm.get_tokenizer()
    def encode(q):
        text=tok.apply_chat_template(template(q),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return list(tok.encode(text,add_special_tokens=False))
    def reset():
        assert not llm.llm_engine.has_unfinished_requests()
        assert llm.llm_engine.reset_prefix_cache() is not False
        torch.npu.synchronize()
    cue=tok.encode(CUE,add_special_tokens=False)
    assert len(cue)==22 and tok.decode(cue)==CUE
    status(dest,'smoke')
    reset()
    sm=llm.generate([dict(prompt_token_ids=encode('Compute 19 + 23.'))],P(temperature=0,max_tokens=160,logprobs=0),use_tqdm=False)[0].outputs[0]
    assert parse(sm.text)=='42' and len(sm.logprobs)==len(sm.token_ids)
    items=get(S/'fresh.json')[d-8::8]
    ids=[x['id'] for x in items]
    seeds={x['id']:x['seed'] for x in items}
    base={x['id']:encode(x['q']) for x in items}
    save(dest/'smoke.json',dict(die=d,text=sm.text,cue=cue,prompt_ids=base))
    def generate(name,keys,prior):
        path=dest/(name+'.json')
        if path.exists():
            blob=get(path)
            assert list(blob['rows'])==keys and blob['arm']==name and blob['die']==d
            return blob['rows']
        status(dest,name,n=len(keys))
        hint=cue if name=='candidate' else []
        limit=64-len(hint) if hint else 2048
        prompts=[];args=[]
        for k in keys:
            ids=base[k]+(prior[k]['tokens'] if prior else [])+hint
            assert len(ids)+limit<=9216
            prompts.append(dict(prompt_token_ids=ids))
            args.append(P(n=1,temperature=.7,top_k=20,top_p=.8,seed=seeds[k]+(name!='initial'),max_tokens=limit,logprobs=0))
        reset()
        t=time.perf_counter()
        outs=llm.generate(prompts,args,use_tqdm=False) if prompts else []
        torch.npu.synchronize()
        wall=time.perf_counter()-t
        rows={}
        for k,x,p,param in zip(keys,outs,prompts,args,strict=True):
            assert x.finished and list(x.prompt_token_ids)==p['prompt_token_ids']
            y=x.outputs[0];g=list(y.token_ids)
            assert y.finish_reason in ('stop','length') and 0<len(g)<=limit
            assert y.finish_reason!='length' or len(g)==limit
            lp=[round(float(v[i].logprob),6) for i,v in zip(g,y.logprobs,strict=True)]
            assert all(math.isfinite(v) for v in lp)
            rows[k]=dict(tokens=g,text=y.text,logp=lp,finish=y.finish_reason,limit=limit,
              prompt=len(x.prompt_token_ids),seed=param.seed,cached=x.num_cached_tokens,
              prompt_sha=hashlib.sha256(json.dumps(p['prompt_token_ids']).encode()).hexdigest())
        save(path,dict(die=d,arm=name,rows=rows,seconds=wall,peak=torch.npu.max_memory_allocated(),t=time.time()))
        return rows
    first=generate('initial',ids,{})
    need=[k for k in ids if first[k]['finish']=='length' and parse(first[k]['text']) is None]
    for arm in (['continue','candidate'] if d%2 else ['candidate','continue']):
        generate(arm,need,first)
    status(dest,'COMPLETE',eligible=len(need))
if __name__=='__main__':
    import sys
    if '--prep' in sys.argv:prep()
    else:
        d=int(os.environ['NPU_DIES'])
        assert d in DIES
        try:run(d)
        except BaseException:
            if (S/str(d)).is_dir():status(S/str(d),'ERROR',trace=traceback.format_exc()[-500:])
            raise
