import unittest
from p0g.score import *
class Score(unittest.TestCase):
    def test_parse(self):
        for v in ['0005','5.00',r'\boxed{5}',r'\frac{10}{2}','+5']:
            self.assertEqual(canonical(v),'5')
        self.assertNotEqual(canonical('5.01'),'5')
        self.assertNotEqual(canonical('5 or 6'),'5')
        self.assertNotEqual(canonical(r'\frac{1}{0}'),'1')
        self.assertEqual(canonical(None),None)
    def test_all(self):
        rows=[]
        for w in range(3):
            arms={k:dict(tokens=3,natural=1,events=[[33,'1' if k=='progress' else '2',0]]) for k in PLAN}
            rows.append(dict(id='A',seed=w,gold='1',trigger=True,initial=None,thinking=True,arms=arms))
            rows.append(dict(id='B',seed=w,gold='1',trigger=False,initial='1',thinking=False,arms={}))
        report=summary(rows)
        self.assertEqual(report['effects']['progress-once']['all']['delta_pp'],25.)
        self.assertEqual(report['effects']['progress-once']['triggered']['delta_pp'],50.)
        self.assertEqual(report['arms']['progress']['all_auc'],.75)
