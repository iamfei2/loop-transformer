"""CPU replay tests with divergent candidates, rejected proposals and natural answers."""
from p2b2.test import Service as Parent
from p2b3.core import *
from p2b3.stream import run_arm
from p2b3.check import validate
from p2b3.select import policy,info
from p2b3.slot import port
from types import SimpleNamespace as NS
from unittest.mock import patch
import copy,unittest

class Mock(Parent):
    def add_request(self,rid,prompt,p):
        super().add_request(rid,prompt,p)
        if p.max_tokens==SHORT:
            i=(p.seed-100-2)%30//2-1
            v=['wrong','25','25','39','17','39','25'][i]
            self.live[rid]=encode(self.s,v+'} unused')
    def step(self):
        out=super().step()
        for v in out:
            r=v.outputs[0]
            lp={r.token_ids[0]:NS(logprob=-2.2)}
            lp.update({i:NS(logprob=-2.5) for i in range(-7,0)})
            r.logprobs=[lp]
        return out
    def trial(self,a):
        b={str(i):dict(q='Check.',tokens=[],seed=100+i*30) for i in range(4)}
        with patch('p1.stream.time.perf_counter',side_effect=lambda:self.now):
            z=run_arm(self,self.s,0,8,0,a,b)
        self.reset()
        return b,z
class Test(unittest.TestCase):
    def test_online(self):
        for s in MODELS:
            for a in MARKS:
                b,z=Mock(s).trial(a)
                validate(s,z,b,0,8,0,a)
                self.assertEqual(z['final']['3'],'42')
                self.assertTrue(all(e[-1]!='77' for e in z['events']))
                accepted=[z['events'][i][-1] for i in z['accepted']]
                self.assertEqual('wrong' in accepted,a=='raw')
                self.assertEqual('0' in z['final'],a!='guard7')
                if a=='fallback':
                    self.assertIn('0',z['marks'][1]['keys'])
                    self.assertNotIn('0',z['marks'][2]['keys'])
                if a=='vote':self.assertNotIn('17',accepted)
                x=copy.deepcopy(z);x['accepted'].pop()
                with self.assertRaises(AssertionError):validate(s,x,b,0,8,0,a)
                if a=='confidence':
                    z['review'][0][1]=0.
                    with self.assertRaises(AssertionError):validate(s,z,b,0,8,0,a)
    def test_protection(self):
        from p2b3.stats import validate_trace,summarize
        ds=[[16,'inside',False,True]]+[[t,'closed',True,True] for t in GRID[1:]]
        e=[17,1,0]
        x=dict(tokens=520,natural=500,events=[e],decisions=ds,
               proposals=[e+[True,True,0,0.,None,None,None],[33,0,1,True,False,1,0.,None,None,-.1]])
        validate_trace('select',x)
        m=summarize([dict(arms=dict(select=x))],'select')
        self.assertEqual(m['phases']['closed']['protected'],1)
        x['proposals'][1][-1]=.1
        with self.assertRaises(AssertionError):validate_trace('select',x)
    def test_raw_to_trace(self):
        import tempfile
        from p2b3 import audit,stats
        from p1.sensitivity import integrate
        for s in MODELS:
            with tempfile.TemporaryDirectory(dir=STATE) as tmp:
                root=Path(tmp)
                names=[]
                for a in order(schedule(s,'confirm'),0,8,0):
                    b,z=Mock(s).trial(a)
                    names.append(f'0-{a}.json')
                    sealed(root/names[-1],z)
                batch=[dict(x,id=k,source='mock',split='confirm') for k,x in b.items()]
                sealed(root/'complete.json',dict(stage=s,part='confirm',block=0,die=8,n=len(batch),files=names))
                with patch.object(audit,'folder',return_value=root),patch.object(audit,'panel',return_value=batch):
                    data=audit.replay(s,'confirm',0,8,{k:'25' for k in b})
                for row in data['rows']:
                    for a,x in row['arms'].items():
                        stats.validate_trace(a,x)
                        self.assertTrue(0<=integrate(x['events'],0,LIMIT)<=1)
                for a in MARKS:
                    stats.summarize(data['rows'],a)

    def test_slots(self):
        self.assertEqual(len({port(d,i) for d in DIES for i in (1,2)}),16)
        with self.assertRaises(AssertionError):port(7,1)
    def test_shape(self):
        for w in range(3):
            ids=[k for d in DIES for b in groups(panel('confirm',w,d)) for k in b]
            self.assertEqual(len(ids),960)
            self.assertEqual(len(set(ids)),960)

class Archive(unittest.TestCase):
    def test_mock_archive(self):
        import tempfile,contextlib
        from p2b3 import core,report,audit
        with tempfile.TemporaryDirectory(dir=STATE) as tmp,contextlib.ExitStack() as stack:
            root=Path(tmp)
            for mod in [core,report,audit]:
                stack.enter_context(patch.object(mod,'R',root))
            stack.enter_context(patch.object(report,'RAW',root))
            refs=[[str(i),'mock','hash'] for i in range(8)]
            save(root/'manifest.json',dict(splits=dict(confirm=dict(order=refs))))
            save(root/'development.json',{s:dict(training_pairs=10) for s in MODELS})
            for s in MODELS:save(root/f'{s}-model.json',dict(n=10,trees=[0.0]*60))
            sealed(root/'gate.json',{s:[{}]*8 for s in MODELS})
            save(root/'devices.jsonl',dict(time=1,dies={'8':dict(core=10,temp=40,hbm=80,phase='timed')}))
            stack.enter_context(patch.object(report,'labels',lambda part:{}))
            def stub(s,part,w,d,y):
                arms=schedule(s,part)
                rows=[dict(id=str((d-8+3*w)%8),seed=w,source='mock',split=part,arms={})]
                stats=[]
                for a in order(arms,w,d,0):
                    ds=[[t,'inside',i>0,True] for i,t in enumerate(MARKS[a])]
                    e=[17,int(a=='select'),0]
                    prop=e+[True,True,0,0.01]+([-1.,1.] if a=='confidence' else [None,None])
                    prop.append(None)
                    rows[0]['arms'][a]=dict(tokens=700,natural=560,proposals=[prop],events=[e],decisions=ds)
                    stats.append(dict(n=1,arm=a,chunk=0,events=1,proposals=1,charged=700,seconds=128,prompt=10,
                                 cached=0,cancelled_tokens=2,requests=1+len(ds)))
                return dict(stage=s,part=part,w=w,d=d,rows=rows,stats=stats)
            stack.enter_context(patch.object(report,'replay',stub))
            stack.enter_context(patch('builtins.print'))
            for s in MODELS:
                p=root/'confirm'/s
                p.mkdir(parents=True)
                save(p/'window.json',dict(start=0,end=2))
            stack.enter_context(patch.object(report,'verified',lambda p:True))
            report.archive('confirm')
            report.verify('confirm')
            self.assertTrue(get(root/'confirm.json')['e2e']['results']['passed'])
            (root/'confirm.json').write_text('{}')
            with self.assertRaises(AssertionError):report.verify('confirm')
