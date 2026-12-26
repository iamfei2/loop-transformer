"""Negative controls for saved request traces. All changes are made in memory."""
import unittest
from copy import deepcopy
from p0e.verify import check,answer,initial,get,E,repeated
from p0e.summary import holm
from p0e.flows import flow

class Corruption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.die=8
        cls.rows,cls.keys=initial(get(E/'questions.json'),8)
        cls.cell='fifo-16'
        cls.z=get(E/'8'/(cls.cell+'.json'))
    def validate(self,a):
        return check(a,8,self.cell,self.rows,self.keys)
    def test_release(self):
        self.assertGreater(self.validate(self.z),0)
        x=flow(self.z,self.keys)
        self.assertEqual(x['natural'],x['refilled']+24)
        self.assertEqual(x['initial_admit'],24)
    def test_negative_controls(self):
        for kind in ['seed','cap','exit','sha','cached','text']:
            with self.subTest(kind=kind):
                z=deepcopy(self.z)
                row=next(iter(z['parts']['natural']['rows'].values()))
                row[kind]=99999999
                with self.assertRaises(AssertionError):self.validate(z)
    def test_missing(self):
        for kind in ('natural','short'):
            z=deepcopy(self.z)
            z['parts'][kind]['rows'].popitem()
            with self.assertRaises(AssertionError):self.validate(z)
    def test_late(self):
        z=deepcopy(self.z);z['seconds']=17.
        with self.assertRaises(AssertionError):self.validate(z)
    def test_queue_count(self):
        z=deepcopy(self.z);z['parts']['natural']['busy'][0]=25
        with self.assertRaises(AssertionError):self.validate(z)
    def test_routing(self):
        z=deepcopy(self.z);z['skipped']=[self.keys[0]]
        with self.assertRaises(AssertionError):self.validate(z)
    def test_holm(self):
        t={j:{'p':p} for j,p in enumerate([.7,.03,.04])}
        holm(t)
        self.assertEqual([round(t[j]['holm'],2) for j in t],[.7,.09,.09])
    def test_judge(self):
        self.assertEqual(answer('5} or 17}'),'5')
        self.assertIsNone(answer('2, 3}'))
        self.assertIsNone(answer('42'))
        self.assertTrue(repeated(list(range(20))*4))

if __name__=='__main__':unittest.main()
