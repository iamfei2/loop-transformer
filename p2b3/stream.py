"""One continuous clock for both architectures, including prompt rendering and prefill."""
from p1.stream import Deadline,Session as Base
from p2b3.core import *
from p2b3.select import info,policy
from p1.core import digest,short_answer,natural_answer,closed
from functools import lru_cache
@lru_cache(maxsize=2)
def predictor(s):return get(R/f'{s}-model.json')

def uncertainty(records):
    assert records
    ent=0.
    for lp,top in records:
        assert math.isfinite(lp) and len(top)==8 and all(math.isfinite(v) for v in top)
        weights=[math.exp(v-max(top)) for v in top]
        total=sum(weights)
        ent+=sum(-p*math.log(p) for w in weights if (p:=w/total)>0)
    return sum(r[0] for r in records)/len(records),ent/len(records)


class Session(Base):
    def __init__(self,svc,s,a,b):
        # Force cold start also for R1. No input from a previous run.
        super().__init__(svc,'e2e',a,b)
        self.stage=s
        self.hist={k:[] for k in b};self.old={};self.prefix={}
        self.model=predictor(s) if a=='select' else None
        self.accepted=[];self.review=[]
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
            if self.arm=='select':self.prefix[k,idx]=body
            suffix=cue(self.stage,text)
            assert len(suffix)<=5
            self.submit(k,idx,len(ids),self.ctx[k]+ids+suffix,x['seed']+2+at//8,SHORT)
            m['keys'].append(k)
        m['end']=self.time.now()
    def submit(self,k,idx,n,ids,seed,limit):
        rid='f'+str(len(self.requests))
        s=self.s
        args=s.P(n=1,seed=seed,temperature=.6,top_p=.95,top_k=20,max_tokens=limit,
                 logprobs=8 if idx>=0 and self.arm=='confidence' else None,detokenize=False,output_kind=s.delta)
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
                if self.arm=='confidence' and v['index']>=0 and r.token_ids:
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
        take=True;avg=entropy=None
        if not nat and self.arm!='raw':
            c=info(p,i,self.prefix.get((k,i),''),len(v['tokens']))
            if self.arm=='confidence':
                avg,entropy=uncertainty(v['prob'])
            take=c is not None
            if take:
                c['logp']=avg
                self.hist[k].append(c)
                take=policy(self.arm,self.hist[k],self.old.get(k),self.prefix.get((k,i),''),self.model)
                if take:self.old[k]=c
        ts=self.time.now()
        if self.time.stopped():return
        if nat:self.natural[k]=p
        if take:
            self.answers[k]=p
            self.accepted.append(len(self.events))
        self.events.append([ts,rid,len(v['tokens']),p])
        self.review.append([start,avg,entropy])
    def run(self):
        s=self.s
        s.reset()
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
              accepted=self.accepted,review=self.review,final=self.answers,cut=cut,seconds=elapsed,t=time.time(),peak=s.memory())

def run_arm(svc,s,w,d,j,a,b):
    return dict(Session(svc,s,a,b).run(),die=d,block=w,chunk=j)
