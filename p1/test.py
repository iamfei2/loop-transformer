import unittest,copy
from unittest.mock import patch
from types import SimpleNamespace as NS
from p1.core import *
from p1.check import validate,initial_check
from p1.stream import run_arm
from p1.sensitivity import integrate
class Mock:
    def __init__(self,s):
        self.s=s;self.now=0.;self.live={};self.e=self
        self.P=NS;self.delta=0;self.special=set()
    def read(self,ids):return decode(self.s,ids)
    def render(self,q):
        self.now+=.05
        return encode(self.s,prompt(self.s,q))
    def sync(self):pass
    def memory(self):return 0
    def reset(self):assert not self.live
    def warm(self,p):self.reset();return .1
    def add_request(self,rid,prompt,p):
        if p.max_tokens==SHORT:
            ids=encode(self.s,'41} unused')
        else:
            text=('' if self.s=='r1' else '<think>')+r'\boxed{77}'+(' x'*180)
            if p.seed==101:text+=r'</think> \boxed{42}'
            ids=encode(self.s,text)+[100]*950
        self.live[rid]=ids
    def abort_request(self,keys):
        for k in keys:del self.live[k]
    def has_unfinished_requests(self):return bool(self.live)
    def step(self):
        self.now+=.25
        return [NS(request_id=k,num_cached_tokens=0,finished=False,outputs=[NS(token_ids=[seq.pop(0)])])
                for k,seq in self.live.items()]
    def trial(self,a):
        s=self.s
        b={str(i):dict(q='Test',tokens=[] if s=='e2e' else encode(s,pre(s) or '<think>'),prompt=[100+i],seed=100+i*30) for i in range(2)}
        with patch('p1.stream.time.perf_counter',side_effect=lambda:self.now):
            v=run_arm(self,s,0,8,0,a,b)
        self.reset()
        return b,v
class Tests(unittest.TestCase):
    def test_all(self):
        for s in PLAN:
            for a in PLAN[s]:
                with self.subTest(s=s,a=a):
                    b,z=Mock(s).trial(a);validate(s,z,b,0,8,0,a)
                    self.assertFalse(any(x[3]=='77' for x in z['events']))
                    if s=='e2e':self.assertGreaterEqual(z['main_at'],.1)
                    if a=='progress':
                        self.assertEqual(z['final'],{'0':'42','1':'41'})
                        self.assertGreater(max(z['busy']),2)
                    if a=='stale':
                        lens={x['prefix_n'] for x in z['requests'].values() if x['index']>=0 and x['k']=='1'}
                        self.assertTrue(len(lens)==1 and (min(lens)>0 if s=='e2e' else min(lens)==0))
    def test_damage(self):
        for s in PLAN:
            b,x=Mock(s).trial('progress')
            for key in ('sha','cap','prefix_n','late','published','budget','arm'):
                z=copy.deepcopy(x);r=z['requests']['f0']
                if key=='late':z['events'][0][0]=500
                elif key=='published':z['final']['0']='77'
                elif key=='budget':z['limit']+=1
                elif key=='arm':z['arm']='once'
                else:r[key]=1234567
                with self.assertRaises(AssertionError):validate(s,z,b,0,8,0,'progress')
    def test_long(self):
        for d in DIES:
            b=panel('long',-1,d)
            initial_check('long',inherited(b,-1,d),b)
    def test_integral(self):
        self.assertEqual(integrate([[1,1,0],[128,0,1]],0,256),127/256)
        self.assertEqual(integrate([[2,1,0]],2,64,'beta31'),1)
        self.assertEqual(integrate([[16,1,0],[32,0,1]],2,64,'discrete'),1/3)
