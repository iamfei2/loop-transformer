"""Tiny CPU-only imitation of streamed one-token responses. No model imports."""
from types import SimpleNamespace as NS
import unittest
from p0e.worker import Service,clock
from p0e.core import *

class Fake:
    def __init__(self):
        self.live={}
    def add_request(self,rid,prompt,args):
        self.live[rid]=[args.seed,args.max_tokens,0]
    def step(self):
        outputs=[]
        for rid,v in tuple(self.live.items()):
            seed,cap,i=v;v[2]+=1
            text={7:'12}foo',8:r'\text{3}} or 5}',9:'4,5} xxx'}.get(seed,'z'*512)
            done=i+1==cap
            part=NS(token_ids=[ord(text[i])],finish_reason='length' if done else None)
            outputs.append(NS(request_id=rid,num_cached_tokens=0,outputs=[part],finished=done))
            if done:del self.live[rid]
        return outputs
    def abort_request(self,ids):
        for k in ids:del self.live[k]
    def has_unfinished_requests(self):return bool(self.live)

def fake():
    s=Service.__new__(Service)
    s.e=Fake();s.P=NS;s.delta=0;s.sync=lambda:None
    s.read=lambda ids:''.join(map(chr,ids))
    return s

class TestStream(unittest.TestCase):
    def test_core(self):test()
    def test_close(self):
        s=fake()
        a=s.stream('s',[(i,[1],16,i) for i in range(7,10)],clock(),10,3,'short',{})
        self.assertEqual([parse_short(s.read(x['tokens'])) for x in a['rows'].values()],['12','3',None])
        self.assertEqual([len(x['tokens']) for x in a['rows'].values()],[3,9,4])
        self.assertFalse(s.e.live)
    def test_queue(self):
        q=[('a',[2],250,2),('b',[3],12,3)]
        for mode in ('live','fifo'):
            s=fake()
            a=s.stream('s',q,clock(),10,1,mode,{'a':[],'b':[]})
            n=128 if mode=='live' else 250
            self.assertEqual(a['rows']['a']['exit'],n)
            self.assertEqual(a['rows']['b']['enter'],n)
            self.assertEqual(a['busy'],[1]*(n+12))
            self.assertEqual(a['rows']['a']['finish'],'repeat' if mode=='live' else 'length')
    def test_skip(self):
        v={str(i):([0]*77 if i%3==0 else list(range(1200))) for i in range(50)}
        r=route('repeat',list(v),v,8)
        self.assertEqual(r,route('live',list(v),v,8))
        self.assertEqual(len(r),len(route('random',list(v),v,8)))
        self.assertNotEqual(r,route('random',list(v),v,8))
        self.assertFalse(route('fifo',list(v),v,8))
    def test_expired(self):
        s=fake()
        a=s.stream('s',[(4,[1],16,4)],clock()-2,1,1,'fifo',{})
        self.assertEqual(a['rows'],{})
if __name__=='__main__':unittest.main()
