"""Record the paired changes and their first two generations, after scoring."""
from followup.design import *
from prepare import parse
def cases():
    raw={r['id']:r['samples'] for f in ROOT.glob('*/h?.json') for r in load(f)['records']}
    label={r['id']:r for r in load(ROOT/'answers.json')}
    qs={r['id']:r['q'] for r in load(ROOT/'hard.json')}
    data={}
    for name in ('hard-replay','hard-tokens'):
        z=load(ROOT/(name+'.json'))['2']
        m=z['metrics']
        hits=z.get('hits') or {k:v['hits'] for k,v in m.items()}
        counts=z.get('counts') or {k:v['counts'] for k,v in m.items()}
        if name=='hard-tokens':
            assert hits['calibrated']==hits['retry_stop']==hits['margin']
        pairs=[]
        for j,i in enumerate(z['ids']):
            delta=hits['calibrated'][j]-hits['uniform'][j]
            if not delta:continue
            samples=raw[i]
            pairs.append(dict(**label[i],q=qs[i],delta=delta,calibrated_count=counts['calibrated'][j],
                initial_finish=[s['finish'] for s in samples[:2]],initial_text=[s['text'] for s in samples[:2]],
                parsed=[parse(s['text']) for s in samples]))
        data[name]=pairs
        print(name,len(pairs),sum(x['delta']>0 for x in pairs),sum(x['delta']>0 and x['initial_finish']==['length','length'] for x in pairs))
    dump(ROOT/'paired-changes.json',data)
if __name__=='__main__':cases()
