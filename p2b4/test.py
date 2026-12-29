import copy,unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
from p2b2.test import Service
from p2b4.core import *
from p2b4.stream import run_arm
from p2b4.check import validate
from p2b4.numeric import number
from p2b4.ranker import JOINT
from p2b4.tree import fit
from p2b4.effects import area,contrasts,decomposition

def models():
    # Latest and most frequent receive different scores. Exact ties favour recency.
    return dict(rank=dict(base=0.,trees=[[10,1.,-.2,.1],[7,0.,0.,.05]]),
                lite=dict(base=0.,trees=[[9,0.,-.1,.1]]),
                select=dict(base=0.,trees=[[0,2.,.1,-.2]]))

class Mock(Service):
    def add_request(self,rid,prompt,p):
        super().add_request(rid,prompt,p)
        if p.max_tokens==SHORT:
            i=(p.seed-100-2)%30//2-1
            v=['not numeric',r'\frac{1}{2}','0.5','7','-17','7','1/2'][i]
            self.live[rid]=encode(self.s,v+'} follow')
    def step(self):
        out=super().step()
        for v in out:
            r=v.outputs[0];t=r.token_ids[0]
            lp={t:NS(logprob=-2.-(t%19)/16)}
            lp.update({i:NS(logprob=-2.7) for i in range(-7,0)})
            r.logprobs=[lp]
        return out
    def trial(self,a):
        b={str(i):dict(q='Check.',tokens=[],seed=100+i*30) for i in range(4)}
        with patch('p1.stream.time.perf_counter',side_effect=lambda:self.now):
            z=run_arm(self,self.s,0,8,0,a,b)
        self.reset()
        return b,z

class Online(unittest.TestCase):
    def setUp(self):
        for mod in ['stream','review']:
            obj=patch('p2b4.'+mod+'.predictors',return_value=models())
            obj.start();self.addCleanup(obj.stop)
    def test_live(self):
        for s in MODELS:
            for a in ARMS:
                b,z=Mock(s).trial(a)
                v=validate(s,z,b,0,8,0,a)
                self.assertEqual(len(v['records']),len(z['events']))
                self.assertNotIn('77',[e[3] for e in z['events']])
                self.assertEqual(z['final']['3'],'42')
                self.assertEqual('0' in z['final'],a!='guard7')
                if a=='fallback':
                    self.assertIn('0',z['marks'][1]['keys'])
                    self.assertNotIn('0',z['marks'][2]['keys'])
                for field in ('final','choices','prefix_n','admit','seed','arm','closed','prior','late'):
                    w=copy.deepcopy(z)
                    if field=='final':w['final']['3']='2'
                    if field=='choices':w['choices'][0][1][next(iter(w['choices'][0][1]))]=99
                    if field=='prefix_n':w['requests']['f4']['prefix_n']+=1
                    if field=='admit':w['requests']['f0']['admit']=-1
                    if field=='seed':w['requests']['f0']['seed']+=1
                    if field=='arm':w['arm']='unrelated'
                    if field=='closed':w['events'][0][3]='leak'
                    if field=='prior':w['marks'][0]['decisions']['0'][2]=True
                    if field=='late':w['events'][-1][0]=129.
                    with self.assertRaises(AssertionError):validate(s,w,b,0,8,0,a)
    def test_noise(self):
        for s in MODELS:
            x=Mock(s).trial('grid')[1];y=Mock(s).trial('repeat')[1]
            for field in ('t','arm'):x.pop(field);y.pop(field)
            for _,p in y['choices']:p['grid']=p.pop('repeat')
            self.assertEqual(x,y)
    def test_full_history(self):
        b,z=Mock('e2e').trial('joint')
        v=validate('e2e',z,b,0,8,0,'joint')
        decisions=[r for r,q in zip(v['records'],z['events']) if z['requests'][q[1]]['k']=='2']
        self.assertEqual([r['v'] for r in decisions],[-1,0,0,1,2,1,0])
        self.assertEqual(decisions[3]['d'][JOINT.index('lite')],-1)
        self.assertEqual(decisions[4]['d'][JOINT.index('lite')],3)
        self.assertEqual(decisions[3]['d'][JOINT.index('rank')],-1)
        self.assertEqual(decisions[3]['d'][JOINT.index('grid')],3)
        z['choices'][0][1]['rank']=2
        with self.assertRaises(AssertionError):validate('e2e',z,b,0,8,0,'joint')
    def test_probability(self):
        b,z=Mock('r1').trial('rank')
        z['requests']['f4']['prob'][0][1][4]=123.
        with self.assertRaises(AssertionError):validate('r1',z,b,0,8,0,'rank')

class Basic(unittest.TestCase):
    def test_scalar(self):
        for raw in ['0.50','1/2',r'\frac12',r'+\tfrac{2}{4}',r'$\frac{1}{2}$','+0.5',r' \(\dfrac{1}{2}\) ']:
            self.assertEqual(number(raw),'1/2')
        for raw in ['1 2','1/0','23,12','-','50%','1;2',r'\frac{1}{0}','2+2','7 m','2 and 1',r'\sqrt{2}','2.3.4',r'\frac12{3}','1e3']:
            self.assertIsNone(number(raw))
        self.assertEqual(number('−0.125'),'-1/8')
        self.assertEqual(number('5/-10'),'-1/2')
    def test_effects(self):
        self.assertEqual(area([(12,1),(25,0),(96,1)]),45/128)
        x=decomposition(.8,.6,.7,.4)
        self.assertAlmostEqual(x['policy'],.25)
        self.assertAlmostEqual(x['stream'],.15)
        r=[dict(id=str(i),cohort=i%4,seed=w,values=x) for i in range(16) for w in range(3)]
        v=contrasts(r)
        self.assertAlmostEqual(v['policy']['by_batch']['ci95'][0],25)
        with self.assertRaises(AssertionError):contrasts(r[:-1])
    def test_unequal_block_sizes(self):
        import numpy as np
        from p2b4.effects import intervals
        rng=np.random.default_rng(444)
        a=rng.normal(0,3,(80,4));w=rng.integers(1,25,80)
        observed=intervals(a,w)
        rng=np.random.default_rng(735428)
        direct=[]
        for _ in range(100):
            ix=rng.integers(len(a),size=(100,len(a)))
            direct.append((a*w[:,None])[ix].sum(1)/w[ix].sum(1)[:,None])
        ref=np.percentile(np.concatenate(direct),[2.5,97.5,1.25,98.75,.625,99.375],axis=0)
        self.assertLess(abs(ref-observed).max(),1.e-9)

    def test_scalar_forms(self):
        from p2b4.audit import parse_check
        from fractions import Fraction
        for i in range(-100,101):
            for j in range(1,21):
                expected=str(Fraction(i,j))
                for t in (f'{i}/{j}',r'\tfrac{'+str(i)+'}{'+str(j)+'}',r'\(\frac{'+str(i)+'}{'+str(j)+r'}\)'):
                    self.assertEqual(parse_check(t),expected)

    def test_train(self):
        m=fit([([[0.],[1.]],1,1.)]*120,trees=5)
        from p2b4.review import output
        self.assertGreater(output(m,[1.]),output(m,[0.]))
        self.assertEqual(m['rows'],240)
    def test_panels(self):
        seen=set()
        for part in ('calib','confirm'):
            ids=[]
            n=960 if part=='calib' else 1920
            cohorts={}
            for w in range(3):
                ids=[]
                for d in DIES:
                    for b in groups(panel(part,w,d)):
                        assert len(b)==24
                        for k,q in b.items():
                            assert set(q)=={'q','id','seed','tokens'} and k not in seen
                            assert cohorts.setdefault(k,set(b))==set(b)
                            ids.append(k)
                self.assertEqual(len(ids),n);self.assertEqual(len(set(ids)),n)
            seen.update(ids)
        for w in range(3):
            for j in range(10):
                seq=[order(ARMS,w,d,j) for d in DIES]
                for col in zip(*seq):self.assertEqual(set(col),set(ARMS))
                self.assertEqual(len({(a,b) for xs in seq for a,b in zip(xs,xs[1:])}),56)
        self.assertEqual(len(seen),2880)

class Release(unittest.TestCase):
    def test_end_to_end(self):
        from p2b4 import audit,report
        import contextlib,tempfile
        from p2b4.stats import trace
        with tempfile.TemporaryDirectory(dir=STATE) as tmp, contextlib.ExitStack() as stack:
            root=Path(tmp)
            for mod in ['stream','review']:
                stack.enter_context(patch('p2b4.'+mod+'.predictors',return_value=models()))
            stack.enter_context(patch.object(report,'R',root))
            stack.enter_context(patch.object(report,'RAW',root))
            save(root/'devices.jsonl',dict(time=1,dies={'8':dict(core=55,hbm=52000,phase='timed',temp=40)}))
            sealed(root/'gate.json',dict(mock=True))
            save(root/'manifest.json',dict(splits=dict(confirm=dict(n=192,sources={'mock':192},
                order=[[str(i),'mock','unused'] for i in range(192)]))))
            stack.enter_context(patch.object(audit,'labels',lambda:({'0':'42','1':'1/2','2':'1/2','3':'42'},
                                                                    {str(i):'mock' for i in range(4)})))
            cells={}
            for s in MODELS:
                p=root/'confirm'/s;p.mkdir(parents=True)
                save(p/'window.json',dict(start=0,end=2))
                for a in ARMS:
                    b,z=Mock(s).trial(a)
                    sealed(p/f'0-{a}.json',z)
                sealed(p/'complete.json',{})
                with patch.object(audit,'pack',return_value=(p,[b],{})):
                    cells[s]=audit.replay((s,0,8))
                bad=copy.deepcopy(cells[s]['rows'][2]['arms']['joint'])
                bad['events'][0]['d'][3]=44
                with self.assertRaises(AssertionError):trace('joint',bad)
                for row in cells[s]['rows']:
                    for arm,entry in row['arms'].items():trace(arm,entry)
            class Local:
                def __init__(self,**kw):pass
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def map(self,f,jobs):
                    for s,w,d in jobs:
                        z=cells[s];qs=[]
                        for pos in range(24):
                            i=8*pos+(d-8+3*w)%8
                            qs.append(dict(z['rows'][pos%4],id=str(i),seed=w,cohort=i%8))
                        st={c['arm']:c for c in z['stats']}
                        def scale(a):
                            c=st[a].copy()
                            for k in ('charged','requests','events','n','cancelled','cached','prompt'):c[k]*=6
                            c['counts']={k:n*6 for k,n in c['counts'].items()}
                            return c
                        yield dict(z,seed=w,die=d,rows=qs,stats=[scale(a) for a in order(ARMS,w,d,0)])
            stack.enter_context(patch.object(report,'ProcessPoolExecutor',Local))
            stack.enter_context(patch.object(report,'guard',lambda:None))
            stack.enter_context(patch.object(report,'complete',lambda s,part:True))
            stack.enter_context(patch('builtins.print'))
            report.archive()
            report.verify()
            doc=get(root/'confirm.json')
            self.assertEqual(doc['models']['r1']['batches'],192)
            self.assertEqual(doc['models']['e2e']['results']['panels']['frac']['runs'],288)
            from p2b4.recount import read,recount
            refs=get(root/'manifest.json')['splits']['confirm']['order']
            for s in MODELS:
                raw=read(root/f'confirm-{s}.json.gz')
                self.assertEqual(recount(s,raw,doc['models'][s],refs),192)
                raw['packs'][0]['rows'][0]['arms']['grid']['events'][0]['d'][0]=30
                with self.assertRaises(ValueError):recount(s,raw,doc['models'][s],refs)
            (root/'confirm.md').write_text('damaged')
            with self.assertRaises(AssertionError):report.verify()
