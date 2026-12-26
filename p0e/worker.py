"""P0-E timed single-die stream with continuous admissions and balanced short answers."""
import os,time,traceback
from collections import deque
from p0e.core import *
from p0d.worker import status
from engine import setup

clock=time.perf_counter

class Service:
    def __init__(self):
        self.llm,self.P=setup()
        import torch
        from vllm.sampling_params import RequestOutputKind
        self.delta=RequestOutputKind.DELTA
        self.sync=torch.npu.synchronize
        self.memory=torch.npu.max_memory_allocated
        self.e=self.llm.llm_engine
        self.tok=self.llm.get_tokenizer()
        self.special=set(self.tok.all_special_ids)
        self.cue=list(self.tok.encode(CUE,add_special_tokens=False))
        assert len(self.cue)==22 and self.read(self.cue)==CUE
    def read(self,ids):return self.tok.decode(ids,skip_special_tokens=True)
    def reset(self):
        assert not self.e.has_unfinished_requests()
        assert self.e.reset_prefix_cache() is not False
        self.sync()
    def warm(self,contexts):
        self.reset()
        t=clock()
        a=self.llm.generate([dict(prompt_token_ids=v) for v in contexts],
                            self.P(temperature=0,max_tokens=1),use_tqdm=False)
        self.sync()
        assert len(a)==len(contexts) and all(len(v.outputs[0].token_ids)==1 for v in a)
        return clock()-t
    def stream(self,name,jobs,start,until,slots,mode,hist):
        # A slot is released only after stop / explicit engine cancellation.
        now=lambda:clock()-start
        short=(mode=='short')
        todo=deque(jobs)
        active={};rows={};ticks=[];busy=[]
        begin=now()
        while (todo or active) and now()<until:
            while todo and len(active)<slots and now()<until:
                k,prompt,cap,seed=todo.popleft()
                rid=f'{name}-{len(rows)}'
                args=self.P(n=1,seed=seed,temperature=.7,top_p=.8,top_k=20,max_tokens=cap,
                         detokenize=False,output_kind=self.delta)
                v=dict(prompt=len(prompt),sha=digest(prompt),seed=seed,cap=cap,tokens=[],cached=None,
                       first=None,last=None,enter=len(ticks),finish=None,admit=now())
                rows[k]=v;active[rid]=k
                self.e.add_request(rid,dict(prompt_token_ids=prompt),args)
            if not active or now()>=until:break
            busy.append(len(active))
            outputs=self.e.step()
            at=now();ticks.append(at)
            cancel=[]
            for res in outputs:
                rid=res.request_id;k=active[rid];v=rows[k]
                if v['cached'] is None:v['cached']=res.num_cached_tokens
                n=len(v['tokens'])
                for part in res.outputs:
                    if part.token_ids:
                        if v['first'] is None:v['first']=at
                        v['tokens'].extend(part.token_ids);v['last']=at
                    if res.finished:v['finish']=part.finish_reason
                ids=v['tokens']
                if len(ids)>n:
                    assert len(ids)==n+1
                    if short and closed(self.read(ids)) is not None:
                        v['finish']='closed'
                    elif mode=='live' and not res.finished and len(ids)%128==0 and repeat(hist[k]+ids):
                        v['finish']='repeat'
                if v['finish'] is not None:
                    v['exit']=len(ticks)
                    if not res.finished:cancel.append(rid)
                    del active[rid]
            if cancel:self.e.abort_request(cancel)
        cut=now()
        if active:
            for k in active.values():
                rows[k].update(finish='cancel',exit=len(ticks))
            self.e.abort_request(list(active))
        self.sync()
        assert not self.e.has_unfinished_requests()
        return dict(rows=rows,steps=ticks,busy=busy,begin=begin,until=until,slots=slots,cut=cut,end=now())
    def smoke(self):
        # Synthetic prompts exercise clipping, independent readmission and abort on actual hardware.
        p=list(self.tok.encode('Calculate 19 + 23. '*32,add_special_tokens=False))
        self.warm([p])
        a=self.stream('checkshort',[('a',p+self.cue,16,101)],clock(),12,1,'short',{})
        print('smoke',len(p),a['rows']['a'],flush=True)
        assert a['rows']['a']['finish']=='closed'
        assert a['rows']['a']['cached']>0
        b=self.stream('checkfill',[(str(i),p,3,101+i) for i in range(3)],clock(),12,1,'fifo',{})
        assert len(b['rows'])==3 and b['rows']['1']['enter']>=b['rows']['0']['exit']
        self.reset()
        c=self.stream('checkcancel',[('a',p,2048,108)],clock(),.5,1,'fifo',{})
        assert c['rows']['a']['finish']=='cancel'
        self.reset()
        return dict(short=a,refill=b,cancel=c,cue=self.cue)
    def trial(self,d,cell,base):
        m=cell.split('-')[0]
        t=int(cell.split('-')[1]) if m!='short' else 16
        keys=list(base);hist={k:v['tokens'] for k,v in base.items()}
        ctx={k:v['prompt']+hist[k] for k,v in base.items()}
        pre=self.warm(list(ctx.values()))
        start=clock()
        skip=route(m,keys,hist,d)
        routed=clock()-start
        parts={};natural={};small={};tails={}
        if m!='short':
            limited=m not in ('direct','tail')
            jobs=[(k,ctx[k],2048 if m=='direct' else 2010,base[k]['seed']+1) for k in keys if k not in skip]
            a=self.stream(cell+'n',jobs,start,t-(.5 if m=='direct' else 3.5),24 if limited else len(keys),m,hist)
            parts['natural']=a
            for k,v in a['rows'].items():
                ids=v['tokens']
                natural[k]=grade(self.read(hist[k]+ids))
                tails[k]=ids[:-1] if ids and ids[-1] in self.special else ids
        nat_at=clock()-start
        if m!='direct':
            jobs=[(k,ctx[k]+tails.get(k,[])+self.cue,16,base[k]['seed']+2)
                  for k in keys if natural.get(k) is None]
            s=self.stream(cell+'s',jobs,start,t-.5,len(keys),'short',hist)
            parts['short']=s
            small={k:parse_short(self.read(v['tokens'])) for k,v in s['rows'].items()}
        result={}
        for k in keys:
            n=natural.get(k) if nat_at<=t else None
            b=small.get(k)
            result[k]=dict(pred=n if n is not None else b,
                        branch='natural' if n is not None else 'short' if b is not None else 'none')
        end=clock()-start
        if end>t:
            for k,v in result.items():
                if v['branch']=='short':v.update(pred=None,branch='none')
        for a in parts.values():
            for v in a['rows'].values():v['text']=self.read(v['tokens'])
        return dict(die=d,cell=cell,limit=t,prewarm=pre,skipped=skip,route_s=routed,parts=parts,
           natural_at=nat_at,seconds=end,published=result,t=time.time(),peak=self.memory())

def main(d,root):
    base={k:v for i in (0,1) for k,v in get(root/f'initial{i}.json')['rows'].items()
          if v['finish']=='length' and v['parsed'] is None}
    assert 0<len(base)<=144
    status(root,'load-queue',n=len(base))
    svc=Service()
    status(root,'smoke-queue')
    sm=svc.smoke()
    save(root/'queue-smoke.json',sm)
    for j,cell in enumerate(schedule(d)):
        p=root/(cell+'.json')
        if p.exists():
            z=get(p)
            assert z['die']==d and z['cell']==cell and list(z['published'])==list(base)
            continue
        status(root,cell,step=j+1,n=len(base))
        z=svc.trial(d,cell,base)
        save(p,z)
    svc.reset()
    status(root,'COMPLETE',n=len(base))
if __name__=='__main__':
    d=int(os.environ['NPU_DIES'])
    assert d in DIES and os.environ['ASCEND_RT_VISIBLE_DEVICES']==str(d)
    root=E/str(d)
    try:main(d,root)
    except BaseException:
        status(root,'ERROR',trace=traceback.format_exc()[-800:])
        raise
