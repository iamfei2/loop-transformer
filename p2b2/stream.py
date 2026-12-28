"""One continuous clock for both architectures, including prompt rendering and prefill."""
from p1.stream import Deadline,Session as Base
from p2b2.core import *

class Session(Base):
    def __init__(self,svc,s,a,b):
        # Force cold start also for R1. No input from a previous run.
        super().__init__(svc,'e2e',a,b)
        self.stage=s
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
            take=self.arm in ('progress','grid') or phase=='inside' or (self.arm=='fallback' and not old)
            m['decisions'][k]=[len(ids),phase,old,take]
            if not take:continue
            suffix=cue(self.stage,text)
            assert len(suffix)<=5
            self.submit(k,idx,len(ids),self.ctx[k]+ids+suffix,x['seed']+2+at//8,SHORT)
            m['keys'].append(k)
        m['end']=self.time.now()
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
              final=self.answers,cut=cut,seconds=elapsed,t=time.time(),peak=s.memory())

def run_arm(svc,s,w,d,j,a,b):
    return dict(Session(svc,s,a,b).run(),die=d,block=w,chunk=j)
