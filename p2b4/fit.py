"""Fit two model-agnostic listwise scorers. Development labels used only here."""
from p2b4.core import *
from p2b4.effects import area,contrasts
from p2b4.ranker import JOINT,Decision,lists
from p2b4.history import private
from p2b4.tree import fit
from p0f.analysis import unpack
from statistics import mean

def examples(rows,probs):
    for r in rows:
        assert not r['dev']
        # Decisions remain in effect until another scalar snapshot or a natural publication.
        active=[p for p in r['log'] if p[2]<0 or p[3]]
        hist=[];targets={}
        for k,(t,y,i,c,body) in enumerate(active):
            if i<0:break
            hist.append(c)
            assert targets.setdefault(c['v'],y)==y and sum(targets.values())<=1
            # No update of any policy can improve accuracy in an all-wrong set.
            if len(targets)<2 or not any(targets.values()):continue
            end=active[k+1][0] if k+1<len(active) else LIMIT
            if end<=t:continue
            candidates=lists(hist,body,probs)
            pos=next(j for j,(ref,x) in enumerate(candidates) if targets[ref['v']])
            yield [x for _,x in candidates],pos,end-t

def policies(row,models):
    log=row['log'];d=Decision(JOINT,models)
    events={a:[] for a in (*JOINT,'oracle')}
    for j,(t,y,i,c,body) in enumerate(log):
        if i<0:
            for a in events:events[a].append((t,y))
        elif c:
            for a,loc in d.accept(c,body).items():
                assert -1<=loc<=j
                if loc!=-1:events[a].append((t,log[loc][1]))
            if y:events['oracle'].append((t,y))
    return {a:area(e) for a,e in events.items()}

def develop(data,models):
    out={}
    for s,rows in data.items():
        old=get(Path('runs/p2b3')/f'{s}-model.json')
        dev=[r for r in rows if r['dev']]
        assert len({r['id'] for r in dev})==384
        evaluated=[]
        for r in dev:
            z=policies(r,dict(models,select=old))
            evaluated.append(dict(id=r['id'],seed=r['seed'],cohort=r['id'],kind=r['kind'],auc=z,
                values={a+'-'+b:z[a]-z[b] for a,b in [('rank','grid'),('rank','select'),('rank','lite'),
                    ('rank','pair'),('lite','grid'),('select','grid')]}))
        def show(panel):
            return dict(auc={a:mean(r['auc'][a] for r in panel) for a in evaluated[0]['auc']},
                        paired={k:dict(pp=v['pp'],ci95=v['by_question']['ci95']) for k,v in contrasts(panel).items()})
        out[s]={k:show([r for r in evaluated if r['kind']==k or k=='all']) for k in ('all','legacy','calib')}
        print(s,out[s]['all'])
    return out

def run():
    metadata={};data={};flats=[];holdout=set();seen=set()
    forbidden={x[0] for x in get(R/'manifest.json')['splits']['confirm']['order']}
    for s in MODELS:
        rows=[]
        for kind in ('legacy','calib'):
            path=private(s,kind);p=unpack(path)
            assert len(p['rows'])==2880 and p['stats']['batches']==len(p['hashes'])==120
            assert all(checksum(Path(f))==v for f,v in p['hashes'].items())
            assert all(r['kind']==kind for r in p['rows'])
            metadata[s+'-'+kind]=dict(private_sha256=checksum(path),stats=p['stats'],hashes=p['hashes'])
            rows.extend(p['rows'])
        assert len({(r['id'],r['seed']) for r in rows})==len(rows)==5760
        for r in rows:
            if r['dev']:holdout.add(r['id'])
            else:seen.add(r['id']);flats.append(r)
        data[s]=rows
    assert len(seen)==1536 and len(holdout)==384 and not seen&holdout and not (seen|holdout)&forbidden
    assert len(flats)==9216
    outputs={};evidence={}
    for a in ('lite','rank'):
        groups=list(examples(flats,a=='rank'))
        print('fitting',a,len(groups),'decisions')
        model=fit(groups)
        outputs[a]=model
        print('model',a,model['width'],model['rows'])
        evidence[a]={k:v for k,v in model.items() if k!='trees'}
    results=develop(data,outputs)
    doc=dict(inputs=metadata,train_ids=len(seen),validation_ids=len(holdout),models=evidence,development=results)
    for a,obj in [*outputs.items(),('development',doc)]:
        f=R/f'{a}.json'
        if not f.exists():save(f,obj)
        assert get(f)==obj
        print(a,checksum(f))
if __name__=='__main__':run()
