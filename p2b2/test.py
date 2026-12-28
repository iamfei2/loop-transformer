from p2.test import Mock
from p2b2.core import *
from p2b2.check import validate
from p2b2.stream import run_arm
from p2b2.offline import replay
from unittest.mock import patch
import copy,unittest

class Service(Mock):
    def add_request(self,rid,prompt,p):
        super().add_request(rid,prompt,p)
        if p.max_tokens==SHORT:return
        opening='' if self.s=='r1' else '<think>'
        before={101:12,131:90,161:1000,191:100}[p.seed]
        body=opening+r'\boxed{77}'+' x'*before+'</think>'+' y'*60
        if p.seed==191:body+=r'\boxed{42}'
        self.live[rid]=encode(self.s,body)+[100]*900
    def trial(self,a):
        b={str(i):dict(q='Check.',tokens=[],seed=100+i*30) for i in range(4)}
        with patch('p1.stream.time.perf_counter',side_effect=lambda:self.now):
            z=run_arm(self,self.s,0,8,0,a,b)
        self.reset()
        return b,z
class Tests(unittest.TestCase):
    def test_online(self):
        for s in MODELS:
            for a in MARKS:
                b,z=Service(s).trial(a)
                validate(s,z,b,0,8,0,a)
                self.assertNotIn('77',[u[-1] for u in z['events']])
                self.assertEqual('42',z['final']['3'])
                self.assertEqual(len(z['marks']),len(MARKS[a]))
                m=z['marks'][0]
                self.assertEqual(m['decisions']['0'][1:3],['closed',False])
                self.assertEqual('0' in m['keys'],a in ('grid','progress','fallback'))
                if a in ('guard4','guard7','fallback'):
                    self.assertNotIn('1',z['marks'][1]['keys'])
                    self.assertNotIn('0',z['marks'][1]['keys'])
                    self.assertIn('2',z['marks'][-1]['keys'])
                    self.assertEqual('0' in z['final'],a=='fallback')
    def test_corruption(self):
        for s in MODELS:
            b,z=Service(s).trial('guard7')
            for j in range(4):
                v=copy.deepcopy(z)
                state=v['marks'][0]['decisions']['0']
                state[j]=[0,'inside',True,True][j]
                with self.assertRaises(AssertionError):validate(s,v,b,0,8,0,'guard7')
            with self.assertRaises(AssertionError):validate(s,z,b,0,8,0,'grid')
    def test_history(self):
        x=dict(previous=0,agree_last_two=False,age=None,thinking=True)
        r=dict(points=[dict(i=i,x=dict(x,elapsed=t)) for i,t in enumerate(GRID[:5])],
               arms={'grid':{'events':[[17,1,0],[33,0,1],[49,0,2],[65,1,3],[81,1,4],[90,0,-1]]}})
        a=replay(r,[0,1,1,0,0,1],'agreement',None)
        self.assertEqual(a,((33-17)/128,0,3,1))
    def test_panels(self):
        for s in MODELS:
            for w in range(3):
                ids=[k for d in DIES for b in groups(panel('confirm',w,d)) for k in b]
                self.assertEqual(len(ids),960)
                self.assertEqual(len(set(ids)),960)
                self.assertEqual(len(groups(panel('confirm',w,8))),5)
                for d in DIES[::2]:
                    a=schedule(s,'confirm')
                    self.assertEqual(order(a,w,d,0),order(a,w,d+1,0)[::-1])

class Archive(unittest.TestCase):
    def test_mock_archive(self):
        import tempfile,contextlib
        from p2b2 import core,report,audit
        with tempfile.TemporaryDirectory(dir=STATE) as tmp,contextlib.ExitStack() as stack:
            root=Path(tmp)
            for mod in [core,report,audit]:
                stack.enter_context(patch.object(mod,'R',root))
            stack.enter_context(patch.object(report,'RAW',root))
            refs=[[str(i),'mock','hash'] for i in range(8)]
            save(root/'manifest.json',dict(splits=dict(confirm=dict(order=refs))))
            save(root/'offline.json',dict(selected=None))
            sealed(root/'gate.json',{s:[{}]*8 for s in MODELS})
            save(root/'devices.jsonl',dict(time=1,dies={'8':dict(core=10,temp=40,hbm=80,phase='timed')}))
            stack.enter_context(patch.object(report,'labels',lambda part:{}))
            def stub(s,part,w,d,y):
                arms=schedule(s,part)
                rows=[dict(id=str((d-8+3*w)%8),seed=w,source='mock',split=part,arms={})]
                stats=[]
                for a in order(arms,w,d,0):
                    ds=[[t,'inside',i>0,True] for i,t in enumerate(MARKS[a])]
                    rows[0]['arms'][a]=dict(tokens=700,natural=560,integer=[True],events=[[17,int(a=='guard7'),0]],decisions=ds)
                    stats.append(dict(n=1,arm=a,chunk=0,events=1,charged=700,seconds=128,prompt=10,
                                 cached=0,cancelled_tokens=2,requests=1+len(ds)))
                return dict(stage=s,part=part,w=w,d=d,rows=rows,stats=stats)
            stack.enter_context(patch.object(report,'replay',stub))
            stack.enter_context(patch('builtins.print'))
            for s in MODELS:
                p=root/'confirm'/s
                p.mkdir(parents=True)
                save(p/'window.json',dict(start=0,end=2))
            report.archive('confirm')
            report.verify('confirm')
            self.assertTrue(get(root/'confirm.json')['e2e']['results']['passed'])
            (root/'confirm.json').write_text('{}')
            with self.assertRaises(AssertionError):report.verify('confirm')
