from p1.report import *
from unittest.mock import patch
import unittest

class Report(unittest.TestCase):
    def test_project(self):
        m=dict(order=[str(i) for i in range(8)],rows=[dict(id=str(i),fresh=True,source='aime24') for i in range(8)])
        for s in PLAN:
            packs=[]
            for w in range(3):
                for d in DIES:
                    k=str((d-8+3*w)%8)
                    arms={a:dict(events=[[1.,int(a=='progress'),0]],natural=2,tokens=4) for a in PLAN[s]}
                    rows=[dict(id=k,seed=w,source='aime24',arms=arms,initial=0)]
                    stats=[dict(arm=a,n=1,charged=4,requests=2) for a in PLAN[s]]
                    packs.append(dict(w=w,d=d,stage=s,rows=rows,stats=stats))
            table=dict(packs=packs,samples=[dict(time=1,dies={'8':dict(phase='timed',core=65,temp=50,hbm=40000)})],window={})
            with patch('p1.report.get',return_value=m):
                t=project(s,table)
                self.assertTrue(t['passed'])
                self.assertEqual(t,json.loads(json.dumps(t)))
                self.assertIn('通过',report(t))
                packs[0]['stats'][0]['charged']=1
                with self.assertRaises(AssertionError):project(s,table)
