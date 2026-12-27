"""One streaming decode. The scheduling loop sees elapsed time and a stop signal."""
import time
from p1.core import *

class Deadline:
    def __init__(self,limit):
        self.start=time.perf_counter()
        self.limit=limit
    def now(self):return time.perf_counter()-self.start
    def stopped(self):return self.now()>=self.limit

class Session:
    def __init__(self,svc,stage,arm,base):
        self.stage=stage;self.first={}
        self.s=svc;self.arm=arm;self.base=base
        self.ctx={} if stage=='e2e' else {k:x['prompt']+x['tokens'] for k,x in base.items()}
        self.nat={};self.active={};self.requests={};self.events=[]
        self.steps=[];self.busy=[];self.marks=[]
        self.answers={};self.natural={};self.braces={}
    def submit(self,k,idx,n,ids,seed,limit):
        rid='f'+str(len(self.requests))
        s=self.s
        args=s.P(n=1,seed=seed,temperature=.6,top_p=.95,top_k=20,max_tokens=limit,
                 detokenize=False,output_kind=s.delta)
        row=dict(k=k,index=idx,prefix_n=n,seed=seed,cap=limit,prompt=len(ids),sha=digest(ids),
                 tokens=[],cached=None,finish=None,enter=len(self.steps),spans=[],admit=self.time.now())
        self.active[rid]=row;self.requests[rid]=row
        if idx<0:self.nat[k]=row
        s.e.add_request(rid,dict(prompt_token_ids=ids),args)
    def main(self):
        self.main_at=self.time.now()
        for k,x in self.base.items():
            if self.time.stopped():break
            self.submit(k,-1,0,self.ctx[k],x['seed']+1,cap(self.stage,self.arm))
    def snapshot(self,idx,at):
        m=dict(index=idx,scheduled=at,t=self.time.now(),step=len(self.steps),keys=[])
        self.marks.append(m)
        for k,x in self.base.items():
            if self.time.stopped():break
            if k in self.natural:continue
            ids=self.nat[k]['tokens'] if k in self.nat and (self.arm!='stale' or self.stage=='e2e') else []
            if ids and ids[-1] in self.s.special:ids=ids[:-1]
            if self.stage=='e2e' and self.arm=='stale':
                if idx==0:self.first[k]=ids.copy()
                ids=self.first[k]
            prefix=self.ctx[k]+ids
            self.submit(k,idx,len(ids),prefix+cue(self.stage,self.s.read(x['tokens']+ids)),x['seed']+2+idx,SHORT)
            m['keys'].append(k)
        m['end']=self.time.now()
    def publish(self,rid,v,p):
        k=v['k'];nat=v['index']<0
        if p is None or (not nat and k in self.natural):return
        if nat and self.natural.get(k)==p:return
        ts=self.time.now()
        if self.time.stopped():return
        if nat:self.natural[k]=p
        self.answers[k]=p
        self.events.append([ts,rid,len(v['tokens']),p])
    def cancel(self,why):
        if self.active:
            for v in self.active.values():
                v.update(exit=len(self.steps),finish=why)
            self.s.e.abort_request(list(self.active));self.active.clear()
        self.s.sync()
        assert not self.s.e.has_unfinished_requests()
    def step(self):
        s=self.s
        self.busy.append(len(self.active))
        outputs=s.e.step()
        self.steps.append(self.time.now())
        tick=len(self.steps)-1
        abort=[]
        for out in outputs:
            rid=out.request_id;v=self.active[rid];k=v['k']
            if v['cached'] is None:v['cached']=out.num_cached_tokens
            ids=v['tokens'];n=len(ids)
            for r in out.outputs:
                ids.extend(r.token_ids)
                if out.finished:v['finish']=r.finish_reason
            if len(ids)>n:
                assert len(ids)==n+1
                runs=v['spans']
                if not runs or sum(runs[-1])!=tick:runs.append([tick,1])
                else:runs[-1][1]+=1
                if v['index']>=0:
                    text=s.read(ids)
                    if closed(text) is not None:
                        v['finish']='closed'
                        self.publish(rid,v,short_answer(text))
                else:
                    x=ids[-1]
                    if x not in self.braces:self.braces[x]='}' in s.read([x])
                    if self.braces[x]:
                        self.publish(rid,v,natural_answer(pre(self.stage)+s.read(self.base[k]['tokens']+ids)))
            if v['finish']:
                if not out.finished:abort.append(rid)
                v['exit']=len(self.steps)
                del self.active[rid]
        if abort:s.e.abort_request(abort)
    def run(self,limit,marks=None):
        a=self.arm;s=self.s
        pre=0.
        if self.stage=='e2e':s.reset()
        else:pre=s.warm(list(self.ctx.values()))
        marks=PLAN[self.stage][a] if marks is None else marks
        self.main_at=None
        self.time=Deadline(limit)
        if self.stage=='e2e':
            self.ctx={k:s.render(x['q']) for k,x in self.base.items()}
        encoded=self.time.now()
        j=0
        if marks and marks[0]==0:
            self.snapshot(0,0);j=1
            while self.active and not self.time.stopped():self.step()
            if not self.active:s.sync()
        if a!='short' and not self.time.stopped():self.main()
        while not self.time.stopped():
            if j<len(marks) and self.time.now()>=marks[j]:
                if a.startswith(('known','cal')):self.cancel('known')
                self.snapshot(j,marks[j]);j+=1
            if self.time.stopped():break
            if self.active:self.step()
            elif j<len(marks) and len(self.natural)<len(self.base):time.sleep(.005)
            else:break
        cut=self.time.now()
        self.cancel('cancel')
        elapsed=self.time.now()
        for v in self.requests.values():
            v['text']=s.read(v['tokens'])
        return dict(stage=self.stage,encoded=encoded,arm=a,limit=limit,prewarm=pre,marks=self.marks,main_at=self.main_at,requests=self.requests,
              steps=self.steps,busy=self.busy,events=self.events,final=self.answers,cut=cut,seconds=elapsed,
              t=time.time(),peak=s.memory())

def run_arm(svc,stage,w,d,j,arm,panel):
    limit=budget(stage,arm,w,d,j)
    result=Session(svc,stage,arm,panel).run(limit)
    return dict(result,die=d,block=w,chunk=j)
