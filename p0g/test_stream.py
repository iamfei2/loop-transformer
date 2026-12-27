"""Model-free one-token engine, virtual deadlines and negative controls."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from copy import deepcopy
from p0d.verify import encode,decode,cue,special
from p0g.core import *
from p0g.stream import run_arm
from p0g.check import validate
class Mock:
    def __init__(self):
        self.live={}
        self.now=0.
        self.e=self;self.P=NS;self.delta=0;self.read=decode;self.cue=cue;self.special=special
    def sync(self):pass
    def memory(self):return 0
    def reset(self):assert not self.live
    def warm(self,p):self.reset();return .1
    def add_request(self,rid,prompt,p):
        k=prompt['prompt_token_ids'][0]
        if p.max_tokens==SHORT:
            out=encode('41} unwanted' if p.seed%30==2 else '1234567} end')
        elif k==100:
            out=encode(' a'*46+r' </think> \boxed{42}')+[100]*260
        else:out=[100]*280
        self.live[rid]=out
    def abort_request(self,keys):
        for k in keys:del self.live[k]
    def has_unfinished_requests(self):return bool(self.live)
    def step(self):
        self.now+=.3
        return [NS(request_id=k,num_cached_tokens=0,finished=False,outputs=[NS(token_ids=[seq.pop(0)])])
                for k,seq in self.live.items()]
    def run(self,a):
        b={str(i):dict(prompt=[100+i],tokens=encode(r'<think> draft \boxed{11}'+ ' x'*1024),seed=30000+i*30) for i in range(2)}
        with patch('p0g.stream.time.perf_counter',side_effect=lambda:self.now):
            v=run_arm(self,0,8,0,a,b)
        self.reset()
        return b,v
class Tests(unittest.TestCase):
    def test_all(self):
        for a in PLAN:
            with self.subTest(a=a):
                b,v=Mock().run(a)
                validate(v,b,0,8,0,a)
                if a=='progress':
                    self.assertEqual(v['final'],{'0':'42','1':'1234567'})
                    self.assertEqual(len(v['marks']),4)
                    self.assertGreater(max(v['busy']),2)
                if a=='stale':
                    self.assertFalse(any(x['prefix_n'] for x in v['requests'].values()))
                if a.startswith('cut_'):self.assertGreaterEqual(v['seconds'],v['limit'])
    def test_hidden(self):
        for x,y in [(r'<think>\boxed{5}',None),(r'<think>\boxed{4}</think> ',None),
                    (r'<think>...</think>\boxed{\frac{1}{2}}',r'\frac{1}{2}'),
                    (r'<think>...</think>\boxed{3}\boxed{',None)]:
            self.assertEqual(natural_answer(x),y)
            self.assertEqual(suffix(x).count(CLOSE),int('</think>' not in x))
    def test_damaged(self):
        b,original=Mock().run('progress')
        for kind in ('time','prefix','answer','spans','skip','charge','overwrite','capacity'):
            with self.subTest(kind=kind):
                t=deepcopy(original)
                if kind=='time':t['events'][0][0]=66.
                if kind=='prefix':t['requests']['f0']['sha']='bad'
                if kind=='answer':t['events'][0][-1]='17'
                if kind=='spans':t['requests']['f0']['spans'][0][1]+=2
                if kind=='skip':t['marks'][1]['keys'].pop()
                if kind=='charge':t['requests']['f0']['cap']+=10
                if kind=='overwrite':t['final']['0']='41'
                if kind=='capacity':t['busy'][0]+=2
                with self.assertRaises(AssertionError):validate(t,b,0,8,0,'progress')
if __name__=='__main__':unittest.main()
