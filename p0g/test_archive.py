from p0g.archive import *
import unittest
from unittest.mock import patch
class ArchiveTest(unittest.TestCase):
    def test_full(self):
        qs=[dict(id=str(i)) for i in range(8)]
        m=dict(rows=[dict(id=x['id'],source='x',fresh=True) for x in qs],counts={'x':8},order=[x['id'] for x in qs])
        packs=[]
        for w in range(3):
            for d in DIES:
                x=panel(qs,w,d)[0]
                r=dict(id=x['id'],source='x',fresh=True,die=d,seed=w,trigger=True,initial_n=2048,
                    initial=0,gold=1,thinking=True,arms={a:dict(tokens=4,natural=1,events=[[2.,int(a=='once'),0]]) for a in PLAN})
                packs.append(dict(d=d,w=w,rows=[r],stats=[dict(arm=a,requests=2,tokens=4) for a in PLAN]))
        trace=dict(packs=packs,samples=[dict(time=10,dies={'9':dict(core=70,hbm=20000,phase='timed',temp=50)})],window={})
        with patch('p0g.archive.get',return_value=m):
            tab=project(trace)
            self.assertFalse(tab['passed'])
            self.assertIn('未通过',report(tab))
            self.assertEqual(tab,json.loads(json.dumps(tab)))
            trace['packs'][0]['stats'][0]['tokens']=0
            with self.assertRaises(AssertionError):project(trace)
