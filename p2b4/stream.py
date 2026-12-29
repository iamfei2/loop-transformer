"""One continuous clock for both architectures, including prompt rendering and prefill."""
from p1.stream import Deadline,Session as Base
from p2b4.core import *
from p2b4.ranker import readers,WITH_PROBS,predictors,candidate,Decision
from p2b4.numeric import number
from p1.core import digest,short_answer,natural_answer,closed

class Session(Base):
    def __init__(self,svc,s,a,b):
        # Force cold start also for R1. No input from a previous run.
        super().__init__(svc,'e2e',a,b)
        self.stage=s
        self.primary='rank' if a=='joint' else a
        self.readers=readers(a)
        self.prefix={};self.texts={k:[] for k in b}
        self.handlers={k:Decision(self.readers,predictors(s)) for k in b}
        self.choices=[]
        assert all(not x['tokens'] for x in b.values())
    def main(self):
        self.main_at=self.time.now()
        for k,x in self.base.items():
            self.submit(k,-1,0,self.ctx[k],x['seed']+1,cap(self.arm))
    def snapshot(self,idx,at):
        m=dict(index=idx,scheduled=at,t=self.time.now(),step=len(self.steps),keys=[],active=len(self.active),decisions={})
        self.marks.append(m)
        for k,x in self.base.items():
            if self.time.stopped():break
            if k in self.natural:continue
            ids=self.nat[k]['tokens']
            if ids and ids[-1] in self.s.special:ids=ids[:-1]
            text=self.s.read(ids)
            body=pre(self.stage)+text
            phase='inside' if body.rfind('<think>')>body.rfind('</think>') else ('closed' if '</think>' in body else 'unknown')
            old=k in self.answers
            take=self.arm not in ('guard7','fallback') or phase=='inside' or (self.arm=='fallback' and not old)
            m['decisions'][k]=[len(ids),phase,old,take]
            if not take:continue
            if self.arm in ('select','joint','rank','lite'):self.prefix[k,idx]=body
            suffix=cue(self.stage,text)
            assert len(suffix)<=5
            self.submit(k,idx,len(ids),self.ctx[k]+ids+suffix,x['seed']+2+at//8,SHORT)
            m['keys'].append(k)
        m['end']=self.time.now()
    def submit(self,k,idx,n,ids,seed,limit):
        rid='f'+str(len(self.requests))
        s=self.s
        args=s.P(n=1,seed=seed,temperature=.6,top_p=.95,top_k=20,max_tokens=limit,
                 logprobs=8 if idx>=0 and self.arm in WITH_PROBS else None,detokenize=False,output_kind=s.delta)
        row=dict(k=k,index=idx,prefix_n=n,seed=seed,cap=limit,prompt=len(ids),sha=digest(ids),
                 tokens=[],prob=[],cached=None,finish=None,enter=len(self.steps),spans=[],admit=self.time.now())
        self.active[rid]=row;self.requests[rid]=row
        if idx<0:self.nat[k]=row
        s.e.add_request(rid,dict(prompt_token_ids=ids),args)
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
                if self.arm in WITH_PROBS and v['index']>=0 and r.token_ids:
                    for token,log in zip(r.token_ids,r.logprobs,strict=True):
                        top=sorted((float(a.logprob) for a in log.values()),reverse=True)[:8]
                        v['prob'].append([float(log[token].logprob),top])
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
    def publish(self,rid,v,p):
        k=v['k'];i=v['index'];nat=i<0
        if p is None or (not nat and k in self.natural):return
        if nat and self.natural.get(k)==p:return
        start=self.time.now()
        if self.time.stopped():return
        j=len(self.texts[k])
        self.texts[k].append(p)
        if nat:
            picked={a:j for a in self.readers}
        else:
            body=self.prefix.get((k,i),'')
            c=candidate(p,i,body,len(v['tokens']),j,v['prob'])
            picked=self.handlers[k].accept(c,body) if c else {a:-1 for a in self.readers}
        # Synchronous publication after scoring. A proposal finishing after the deadline
        # never reaches the external answer even if the model token arrived on time.
        ts=self.time.now()
        if self.time.stopped():return
        if nat:self.natural[k]=p
        ref=picked[self.primary]
        if ref>=0:self.answers[k]=self.texts[k][ref]
        self.events.append([ts,rid,len(v['tokens']),p])
        self.choices.append([start,picked])
    def run(self):
        s=self.s
        s.reset()
        number.cache_clear()
        marks=MARKS[self.arm]
        self.time=Deadline(LIMIT)
        self.ctx={k:s.render(x['q']) for k,x in self.base.items()}
        encoded=self.time.now()
        self.main()
        j=0
        while not self.time.stopped():
            if j<len(marks) and self.time.now()>=marks[j]:
                self.snapshot(j,marks[j]);j+=1
            if self.time.stopped():break
            if self.active:self.step()
            elif j<len(marks) and len(self.natural)<len(self.base):time.sleep(.005)
            else:break
        cut=self.time.now()
        self.cancel('cancel')
        elapsed=self.time.now()
        for v in self.requests.values():v['text']=s.read(v['tokens'])
        return dict(stage=self.stage,encoded=encoded,arm=self.arm,limit=LIMIT,prewarm=0,marks=self.marks,
              main_at=self.main_at,requests=self.requests,steps=self.steps,busy=self.busy,events=self.events,
              choices=self.choices,final=self.answers,cut=cut,seconds=elapsed,t=time.time(),peak=s.memory())

def run_arm(svc,s,w,d,j,a,b):
    return dict(Session(svc,s,a,b).run(),die=d,block=w,chunk=j)
