import unittest,copy
from unittest.mock import patch
from types import SimpleNamespace as NS
from p2.core import *
from p2.check import validate
from p2.stream import run_arm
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
        b={str(i):dict(q='Test',tokens=[],prompt=[100+i],seed=100+i*30) for i in range(2)}
        with patch('p1.stream.time.perf_counter',side_effect=lambda:self.now):
            v=run_arm(self,s,0,8,0,a,b)
        self.reset()
        return b,v
class Tests(unittest.TestCase):
    def test_all(self):
        for s in MODELS:
            for a in MARKS:
                with self.subTest(s=s,a=a):
                    b,z=Mock(s).trial(a);validate(s,z,b,0,8,0,a)
                    self.assertFalse(any(x[3]=='77' for x in z['events']))
                    self.assertGreaterEqual(z['main_at'],.1)
                    if a=='progress':
                        self.assertEqual(z['final'],{'0':'42','1':'41'})
                        self.assertGreater(max(z['busy']),2)
                    if a=='stale':
                        lens={x['prefix_n'] for x in z['requests'].values() if x['index']>=0 and x['k']=='1'}
                        self.assertTrue(len(lens)==1 and min(lens)>0)
    def test_damage(self):
        for s in MODELS:
            b,x=Mock(s).trial('progress')
            for key in ('sha','cap','prefix_n','late','published','budget','arm'):
                z=copy.deepcopy(x);r=z['requests']['f0']
                if key=='late':z['events'][0][0]=500
                elif key=='published':z['final']['0']='77'
                elif key=='budget':z['limit']+=1
                elif key=='arm':z['arm']='once'
                else:r[key]=1234567
                with self.assertRaises(AssertionError):validate(s,z,b,0,8,0,'progress')
    def test_integral(self):
        self.assertEqual(integrate([[1,1,0],[128,0,1]],0,256),127/256)
        self.assertEqual(integrate([[2,1,0]],2,64,'beta31'),1)
        self.assertEqual(integrate([[16,1,0],[32,0,1]],2,64,'discrete'),1/3)

class TestPlan(unittest.TestCase):
    def test_schedules(self):
        for single in ONCE:
            for pair in PAIRS:
                arms=list(dict.fromkeys(['direct','t16','t32','t64',single,pair,'uniform','progress','stale']))
                for w in range(3):
                    for j in range(3):
                        for d in DIES[::2]:self.assertEqual(order(arms,w,d,j),order(arms,w,d+1,j)[::-1])
    def test_dataset(self):
        seen=set()
        for name,n in [('dev',384),('confirm',576),('collect',5120)]:
            for w in range(ROUNDS[name]):
                batches=[b for d in DIES for b in groups(panel(name,w,d))]
                ids=[k for b in batches for k in b]
                self.assertEqual(len(set(ids)),n)
                self.assertEqual(len(ids),n)
                self.assertTrue(all(23<=len(b)<=24 for b in batches))
                if not w:
                    self.assertFalse(set(ids)&seen)
                    seen.update(ids)
        self.assertEqual(len(seen),6080)
    def test_collect(self):
        from p2.trajectory import points
        from p2.stats import collection
        for s in MODELS:
            b,z=Mock(s).trial('grid')
            v=validate(s,z,b,0,8,0,'grid')
            labels={'0':'41','1':'42'}
            pts=points(s,z,b,labels)
            self.assertEqual(pts['0'][0]['y']['delta'],1)
            self.assertEqual(pts['1'][1]['y']['delta'],0)
            self.assertTrue(pts['1'][2]['x']['agree_last_two'])
            other=points(s,z,b,{'0':'4','1':'41'})
            self.assertEqual([p['x'] for p in other['1']],[p['x'] for p in pts['1']])
            rows=[dict(id=k,split='valid',points=pts[k],arms=dict(grid=dict(tokens=v['per_item'][k],
                    natural=len(z['requests']['f'+k]['tokens'])))) for k in b]
            self.assertEqual(collection(rows)['valid']['improvements'],1)
    def test_choice(self):
        from p2.stats import choose,estimate,confirm
        arms={a:dict(events=[[t,int(t==48),i] for i,t in enumerate(m)],tokens=8,natural=5) for a,m in MARKS.items()}
        rows=[dict(id=str(i),seed=w,arms=arms,source='test') for i in range(4) for w in range(3)]
        choice=choose(rows)
        self.assertEqual(choice['single'],'t48')
        self.assertEqual(choice['pair'],'p16_48')
        self.assertEqual(estimate(rows,'t48','t16')['ci975'],[62.5,62.5])
        with self.assertRaises(AssertionError):estimate(rows[:-1],'t48','t16')
        self.assertFalse(confirm(rows,choice)['passed'])

class TestArchive(unittest.TestCase):
    def test_mock_archive(self):
        from p2 import core,report,audit
        import tempfile,contextlib
        with tempfile.TemporaryDirectory(dir=STATE) as tmp,contextlib.ExitStack() as stack:
            root=Path(tmp)
            for mod in [core,report,audit]:
                stack.enter_context(patch.object(mod,'R',root))
            refs={name:dict(order=[[name+str(i),'mock','sha'] for i in range(8)]) for name in ['dev','confirm','train','valid']}
            save(root/'manifest.json',dict(splits=refs))
            sealed(root/'gate.json',{s:[] for s in MODELS})
            save(root/'devices.jsonl',dict(time=1,dies={'8':dict(core=10,temp=40,hbm=80,phase='timed')}))
            stack.enter_context(patch.object(report,'labels',lambda part:{}))
            def stub(s,part,w,d,y):
                arms=schedule(s,part)
                rows=[dict(id=refs[name]['order'][(d-8+3*w)%8][0],source='mock',seed=w,split=name,
                           arms={a:dict(tokens=4,natural=4,events=[]) for a in arms},points=[]) for name in splits(part)]
                return dict(stage=s,part=part,w=w,d=d,rows=rows,stats=[
                    dict(n=len(rows),arm=a,chunk=0,events=0,charged=len(rows)*4,seconds=128,prompt=10,
                         cached=0,cancelled_tokens=2,requests=len(rows)) for a in order(arms,w,d,0)])
            stack.enter_context(patch.object(report,'replay',stub))
            stack.enter_context(patch.object(report,'RAW',root))
            stack.enter_context(patch('builtins.print'))
            for part in ['dev','confirm','collect']:
                for s in MODELS:
                    folder=root/part/s
                    folder.mkdir(parents=True)
                    save(folder/'window.json',dict(start=0,end=2))
                report.archive(part)
                report.verify(part)
            f=root/'collect.json'
            f.write_text('{}')
            with self.assertRaises(AssertionError):report.verify('collect')
