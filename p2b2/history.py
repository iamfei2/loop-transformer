"""Recover anonymous equality classes of previously published answers per trajectory."""
from p2.core import *
from p0g.score import canonical
from p0f.analysis import compress,unpack
from p2.check import ticks_of,excluded
from bisect import bisect_left

OUT=Path('runs/p2b2')
def recover(s):
    classes={}
    for pack in unpack(R/f'collect-{s}.json.gz')['packs']:
        w,d=pack['w'],pack['d']
        root=folder(s,'collect',w,d)
        rows={r['id']:r for r in pack['rows'] if r['split']=='valid'}
        for j in range(27):
            f=f'{j}-grid.json';p=root/f
            assert verified(p) and checksum(p)==pack['hashes'][f]
            z=get(p);req=z['requests']
            for v in req.values():
                k=v['k']
                if v['index']!=-1 or k not in rows:continue
                key=f'{w}:{k}'
                assert key not in classes
                r=rows.pop(k)
                ns=ticks_of(v)
                for pt in r['points']:
                    mark=z['marks'][pt['i']]
                    tail=v['tokens'][:bisect_left(ns,mark['step'])]
                    if tail and tail[-1] in excluded(s):tail.pop()
                    body=pre(s)+decode(s,tail)
                    assert len(tail)==pt['x']['tokens']
                    assert pt['x']['thinking']==(body.rfind('<think>')>body.rfind('</think>'))
                seen={};ids=[]
                for ts,rid,n,ans in z['events']:
                    u=req[rid]
                    if u['k']!=k:continue
                    assert [ts,u['index']]==r['arms']['grid']['events'][len(ids)][::2]
                    ids.append(seen.setdefault(canonical(ans),len(seen)))
                assert len(ids)==len(r['arms']['grid']['events'])
                classes[key]=ids
        assert not rows
    assert len(classes)==2048
    path=OUT/f'equality-{s}.json.gz'
    if not path.exists():compress(path,classes)
    assert unpack(path)==classes
    print('PASS validation prefix + equality',s,len(classes))
if __name__=='__main__':
    for s in MODELS:recover(s)
