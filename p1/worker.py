"""One trained model per physical die, no ground truth, no sharing between conditions."""
import sys,traceback
from p1.core import *
from p1.check import validate,initial_check
from p1.stream import run_arm
from p0e.worker import Service as Base

class Service(Base):
    def __init__(self,s):
        import torch,torch_npu
        from vllm import LLM,SamplingParams
        from vllm.sampling_params import RequestOutputKind
        assert torch.npu.device_count()==1
        path=model(s)
        assert path.resolve()==Path.cwd()/path
        self.s=s
        self.llm=LLM(model=str(path.resolve()),tensor_parallel_size=1,dtype='bfloat16',max_model_len=12288,
             max_num_seqs=96,max_num_batched_tokens=4096,gpu_memory_utilization=.78,enforce_eager=True,
             enable_prefix_caching=True,seed=812,disable_log_stats=True)
        self.P=SamplingParams;self.delta=RequestOutputKind.DELTA
        self.sync=torch.npu.synchronize;self.memory=torch.npu.max_memory_allocated
        self.e=self.llm.llm_engine;self.tok=self.llm.get_tokenizer()
        self.special=set(self.tok.all_special_ids)
        if s=='r1':
            # The installed Transformers Llama wrapper reinterprets the byte-level vocab.
            # Encode and decode from the pinned upstream tokenizer.json instead.
            self.special={k for k,v in tok(s).get_added_tokens_decoder().items() if v.special}
            self.read=lambda ids:decode('r1',ids)
            assert self.tok.eos_token_id==128001

        assert self.read(encode(s,'<think>\n</think>'))=='<think>\n</think>'
        assert all(len(cue(s,x))<=5 for x in ('','<think>','</think>'))
        self.render('Probe.')
    def render(self,q):
        text=self.tok.apply_chat_template(template(q),tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert text==prompt(self.s,q)
        ids=encode('r1',text) if self.s=='r1' else list(self.tok.encode(text,add_special_tokens=False))
        assert len(ids)<=4096
        return ids

def sample(svc,qs,w,d,i):
    svc.reset()
    prompts=[dict(prompt_token_ids=svc.render(x['q'])) for x in qs]
    params=[svc.P(temperature=.6,top_p=.95,top_k=20,detokenize=False,max_tokens=2048,seed=x['seed']) for x in qs]
    start=time.perf_counter()
    out=svc.llm.generate(prompts,params,use_tqdm=False)
    svc.sync();dt=time.perf_counter()-start
    rows={}
    for x,p,v in zip(qs,prompts,out,strict=True):
        ids=list(v.outputs[0].token_ids)
        assert list(v.prompt_token_ids)==p['prompt_token_ids']
        txt=svc.read(ids)
        rows[x['id']]=dict(prompt=p['prompt_token_ids'],seed=x['seed'],tokens=ids,text=txt,
          finish=v.outputs[0].finish_reason,parsed=natural_answer(pre('r1')+txt),cached=v.num_cached_tokens)
    return dict(rows=rows,die=d,block=w,part=i,seconds=dt,peak=svc.memory(),t=time.time())
def run(s,d,dev):
    status(s,d,-1 if dev else 0,'loading')
    svc=Service(s)
    for w in ([-1] if dev else range(3)):
        root=folder(s,w,d)
        root.mkdir(exist_ok=True,parents=True)
        if verified(root/'complete.json'):
            assert all(verified(root/k) for k in get(root/'complete.json')['files'])
            continue
        batch=panel(s,w,d);rows={};files=[]
        if s=='e2e':rows={x['id']:dict(x,tokens=[]) for x in batch}
        elif s=='long':rows=inherited(batch,w,d)
        else:
            for i,start in enumerate(range(0,len(batch),48)):
                p=root/f'initial{i}.json'
                if (R/'PAUSE').exists():status(s,d,w,'PAUSED');return
                part=batch[start:start+48]
                status(s,d,w,'initial',part=i,n=len(part))
                if not verified(p):sealed(p,sample(svc,part,w,d,i))
                z=get(p)
                assert (z['block'],z['die'],z['part'])==(w,d,i)
                files.append(p.name);rows.update(z['rows'])
        initial_check(s,rows,batch)
        batches=groups(s,rows)
        if dev:assert batches
        for j,b in enumerate(batches):
            for a in (['progress'] if dev else arms(s,w,d,j)):
                p=root/f'{j}-{a}.json'
                files.append(p.name)
                if (R/'PAUSE').exists():status(s,d,w,'PAUSED');return
                status(s,d,w,'timed',chunk=j,chunks=len(batches),arm=a,n=len(b))
                if not verified(p):sealed(p,run_arm(svc,s,w,d,j,a,b))
                z=get(p)
                stats=validate(s,z,b,w,d,j,a)
                print('validated',a,stats['tokens'],stats['events'],round(z['seconds'],3),flush=True)
                if dev:
                    assert len(z['marks'])>=2 and max(z['busy'])>len(b)
                    assert any(x['index']>0 and x['prefix_n'] and x['cached'] for x in z['requests'].values())
                    assert z['events']
        sealed(root/'complete.json',dict(stage=s,block=w,die=d,n=len(rows),chunks=len(batches),
           trigger=sum(map(len,batches)),files=files,t=time.time()))
    svc.reset()
    status(s,d,w,'DEV_PASS' if dev else 'COMPLETE')
if __name__=='__main__':
    d=int(os.environ['NPU_DIES']);stage,mode=sys.argv[1:]
    assert d in DIES and str(d)==os.environ['ASCEND_RT_VISIBLE_DEVICES'] and mode in ('dev','official') and stage in PLAN
    try:run(stage,d,mode=='dev')
    except BaseException:
        status(stage,d,-1,'ERROR',trace=traceback.format_exc()[-1300:])
        raise
