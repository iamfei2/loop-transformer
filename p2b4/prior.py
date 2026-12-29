"""Reconstruct the missing Select-on-Grid crossing from the B3 raw prefixes on this host."""
from p2b3.core import MODELS,R as B3,folder,checksum,verified,get,save,pre,decode
from p2b3.select import info,policy
from p0f.analysis import unpack,compress
from followup.verify import check_hashes
from p2b4.core import R
from p2b4.effects import area,contrasts,decomposition
import sys

def raw(s):
    model=get(B3/f'{s}-model.json')
    out=[]
    index={k:i for i,(k,*_) in enumerate(get(B3/'manifest.json')['splits']['confirm']['order'])}
    data=unpack(B3/f'confirm-{s}.json.gz')
    for pack in data['packs']:
        d,w=pack['d'],pack['w']
        root=folder(s,'confirm',w,d)
        rows={r['id']:r['arms'] for r in pack['rows']}
        for j in range(5):
            qs=list(rows)[j::5]
            assert len(qs)==24 and len({index[k]%40 for k in qs})==1
            cell={k:dict(id=k,seed=w,cohort=index[k]%40,masks={}) for k in qs}
            for a in ('select','grid'):
                name=f'{j}-{a}.json';p=root/name
                assert verified(p) and checksum(p)==pack['hashes'][name]
                z=get(p);req=z['requests']
                nat={v['k']:v['tokens'] for v in req.values() if v['index']==-1}
                assert list(nat)==qs
                old={};logs={k:[] for k in qs}
                for k in qs:cell[k]['masks'][a]=[]
                for n,(ts,rid,size,text) in enumerate(z['events']):
                    r=req[rid];k=r['k'];i=r['index']
                    mask=cell[k]['masks'][a]
                    pt=rows[k][a]['proposals'][len(mask)]
                    assert [ts,i]==[pt[0],pt[2]] and (n in z['accepted'])==pt[4]
                    accept=True
                    if i>=0:
                        body=pre(s)+decode(s,nat[k][:r['prefix_n']])
                        c=info(text,i,body,size)
                        assert (c is not None)==pt[3]
                        accept=False
                        if c:
                            logs[k].append(c)
                            accept=policy('select',logs[k],old.get(k),body,model)
                            if accept:old[k]=c
                    if a=='select':assert pt[4]==accept
                    mask.append(accept)
            out.extend(cell.values())
    return out

def verify(s,masks):
    rows=[]
    source=unpack(B3/f'confirm-{s}.json.gz')
    panel={(r['id'],r['seed']):r['arms'] for p in source['packs'] for r in p['rows']}
    assert len(panel)==len(masks)==2880
    for r in masks:
        sample=panel.pop((r['id'],r['seed']))
        def y(stream,which):
            proposals=sample[stream]['proposals'];m=r['masks'][stream]
            gated=[];base=[]
            for p,v in zip(proposals,m,strict=True):
                assert type(v)==bool and (not v or p[3] or p[2]<0) and (p[2]>=0 or v)
                if v:gated.append(p[:3])
                if p[3] or p[2]<0:base.append(p[:3])
            assert (gated if stream=='select' else base)==sample[stream]['events']
            return area(gated if which=='select' else base)
        vals=decomposition(y('select','select'),y('select','grid'),y('grid','select'),y('grid','grid'))
        rows.append(dict(r,values=vals))
    out=contrasts(rows)
    result=get(B3/'confirm.json')[s]['results']
    assert abs(out['live']['pp']-result['contrasts']['select-grid']['delta_pp'])<1e-9
    assert abs(out['on_treatment']['pp']-result['replay']['select-all']['delta_pp'])<1e-9
    return out

if __name__=='__main__':
    assert sys.argv[1] in ('export','verify')
    check_hashes(B3/'confirm.sha256')
    path=R/'b3-cross.json.gz';result=R/'b3-effects.json'
    if sys.argv[1]=='export':
        masks={s:raw(s) for s in MODELS}
        if not path.exists():compress(path,masks)
        assert unpack(path)==masks
    masks=unpack(path)
    out={s:verify(s,masks[s]) for s in MODELS}
    if sys.argv[1]=='export' and not result.exists():save(result,out)
    assert get(result)==out
    for s in MODELS:
        print(s,{k:(v['pp'],v['by_batch']['ci95']) for k,v in out[s].items()})
