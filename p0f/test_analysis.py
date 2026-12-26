"""CPU-only clock, aggregation, validation and compression regression controls."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from p0d.verify import encode,decode
from p0f.archive import *
from p0f.test_stream import Mock
from p0f.stream import run_arm

class AnalysisTest(unittest.TestCase):
    def test_integral(self):
        trace1=[[.2,'1',0],[33,'2',1],[55,'3',2]]
        self.assertEqual(auc(trace1,'1'),.5)
        self.assertAlmostEqual(auc(trace1,'3'),9/62)
        self.assertEqual(at(trace1,32.999),'1')
        self.assertEqual(at(trace1,33),'2')
        self.assertEqual(at([],64),None)
        self.assertEqual(auc([[64,'4',0]],'4'),0)
        self.assertEqual([x[1] for x in trace([[3,'1',0],[5,'2',1],[6,'2',2],[9,'4',-1]],select=True)],['1','2','4'])
    def test_cluster(self):
        result=cluster([('a',1),('a',-1),('b',0)])
        self.assertEqual(result['n'],3)
        self.assertEqual(result['ids'],2)
        self.assertEqual(result['ci_pp'],[0.,0.])
        self.assertEqual(compare([1,0],[0,1])['exact_p'],1)
    def test_telemetry(self):
        row=dict(phase='timed',core=83,hbm=16000,temp=60)
        samples=[dict(time=t,dies={'8':row}) for t in (1,11,55)]
        result=resource_stats(samples)
        self.assertEqual(result['phases']['timed']['core_mean'],83)
        self.assertEqual(result['excluded_gaps'],[44])
        self.assertAlmostEqual(result['sampled_die_hours'],10/3600)
        with self.assertRaises(AssertionError):
            resource_stats([dict(time=1,dies={'7':row})])
    def test_roundtrip(self):
        # All mock test material lives in an automatically removed project temp directory.
        with tempfile.TemporaryDirectory(dir='.runtime') as name:
            tmp=Path(name)
            q=[dict(id=str(i),seed=30000+i*30,q='What is 19 + 23?',domain='unit',source='unit') for i in range(1536)]
            y={x['id']:'42' for x in q}
            root=tmp/'test'
            root.mkdir()
            batch=items(q,0,8)
            prompt=encode('<|im_start|>user\n'+template(q[0]['q'])[0]['content']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            for i in (0,1):
                rows={}
                for j,x in enumerate(batch[i*96:(i+1)*96]):
                    ids=[100]*2048 if j==0 else encode('done')
                    rows[x['id']]=dict(seed=x['seed'],prompt=prompt,tokens=ids,text=decode(ids),
                                      finish='length' if j==0 else 'stop',parsed=None)
                sealed(root/f'initial{i}.json',dict(die=8,block=0,part=i,seconds=1,rows=rows))
            b=groups(initial(root))[0]
            fs=['initial0.json','initial1.json']
            for j,a in enumerate(arms(0,8,0)):
                s=Mock()
                with patch('p0f.stream.time.perf_counter',side_effect=lambda:s.now):
                    z=run_arm(s,0,8,0,a,b)
                z['t']=j+1.
                fs.append('0-'+a+'.json')
                sealed(root/fs[-1],z)
            sealed(root/'complete.json',dict(die=8,block=0,chunks=1,trigger=2,files=fs))
            with patch('p0f.archive.ARCH',tmp),patch('p0f.archive.folder',return_value=root):
                pack(0,8,q,y)
                u=from_zip(raw_name(0,8),0,8,q,y)
                v=unpack(score_name(0,8))
                self.assertEqual(json.loads(json.dumps(u)),v)
                self.assertEqual(summarize([v],False)['eligible'],2)
if __name__=='__main__':unittest.main()
