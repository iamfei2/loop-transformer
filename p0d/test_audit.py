"""CPU negative controls. Only mutate in-memory copies of archived requests."""
from copy import deepcopy
import unittest
from p0d.verify import R,initial_check,cell_check,get,integer
from p0d.common import grade

class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.die=14
        p=R/str(cls.die)
        cls.cell='hot-rewind'
        cls.trial=get(p/(cls.cell+'.json'))
        cls.rows=get(p/'initial.json')['rows']
        cls.keys=initial_check(cls.rows,get(R/'questions.json')[cls.die-8::8])
        cls.key=next(iter(cls.trial['parts']['short']['rows']))

    def validate(self,t):
        return cell_check(t,self.die,self.cell,self.rows,self.keys)

    def test_original(self):
        self.assertGreater(self.validate(self.trial),len(self.keys))

    def test_corruption(self):
        for section,field,bad in [('natural','sha','bad'),('short','seed',0),
                      ('natural','cap',2048),('short','text',''),('natural','admit',100.)]:
            with self.subTest(section=section,field=field):
                t=deepcopy(self.trial)
                t['parts'][section]['rows'][self.key][field]=bad
                with self.assertRaises(AssertionError):self.validate(t)

    def test_omitted_request(self):
        t=deepcopy(self.trial)
        del t['parts']['short']['rows'][self.key]
        with self.assertRaises(AssertionError):self.validate(t)

    def test_too_late(self):
        t=deepcopy(self.trial)
        self.assertTrue(any(x['branch']=='short' for x in t['published'].values()))
        t['seconds']=64.1
        with self.assertRaises(AssertionError):self.validate(t)

    def test_parser(self):
        for text,pred in [(r'\boxed{(C) 93}','93'),(r'\boxed{0}','0'),
                       (r'\boxed{4} and \boxed{n=12}','12'),(r'\boxed{(B)}',None),
                       (r'\boxed{n=4/3}',None),(r'\boxed{2}\boxed{15',None)]:
            self.assertEqual(grade(text),pred)
            self.assertEqual(integer(text),pred)

if __name__=='__main__':unittest.main()
