"""Replay publications in timestamp order, with policy-specific observable histories."""
from p2.core import MODELS,Path,get,save,R as OLD,checksum
from p2b2.learn import fit,decide
from p0f.analysis import unpack,at
from p1.sensitivity import integrate
from followup.verify import check_hashes
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
import sys
R=Path('runs/p2b2')
LEARN=('lr','gb','phase_lr','phase_gb')
RULES=('progress','guard4','grid','guard7','fallback','agreement',*LEARN,'oracle')

def choose(a,model,i,x):
    if a in ('guard4','progress') and i not in (0,1,3,5):return False
    if a=='fallback':return x['thinking'] or not x['previous']
    if a in ('guard4','guard7','agreement','phase_lr','phase_gb') and not x['thinking']:return False
    if a=='agreement':return not (i>=3 and x['agree_last_two'])
    if a in LEARN:return decide(model,a.split('_')[-1],x)
    assert a in ('progress','grid','guard4','guard7')
    return True

def replay(r,classes,a,model):
    log=r['arms']['grid']['events']
    assert len(log)==len(classes)
    keep=set()
    for p in r['points']:
        i=p['i'];x=p['x'];t=x['elapsed']
        old=[(ts,c) for (ts,_,j),c in zip(log,classes) if ts<=t and j in keep]
        state=dict(x,previous=len(old),agree_last_two=len(old)>1 and old[-1][1]==old[-2][1],
                   age=t-old[-1][0] if old else None)
        if a=='grid':assert x==state
        take=(p['y']['hit']==1) if a=='oracle' else choose(a,model,i,state)
        if take:keep.add(i)
    events=[u for u in log if u[2]<0 or u[2] in keep]
    return integrate(events,0,128),int(at(events,128)==1),len(keep),int(bool(events))

def paired(rows,z,base):
    diffs=defaultdict(list)
    for r,t,b in zip(rows,z,base,strict=True):diffs[r['id']].append(t[0]-b[0])
    assert len(diffs)==1024 and all(len(v)==2 for v in diffs.values())
    x=np.array([mean(v) for v in diffs.values()])*100
    g=np.random.default_rng(74613)
    boot=np.concatenate([x[g.integers(len(x),size=(100,len(x)))].mean(axis=1) for _ in range(100)])
    return dict(pp=float(x.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                ci99375=np.percentile(boot,[.3125,99.6875]).tolist())
def slices(rows):
    pts=[p for r in rows for p in r['points']]
    def one(xs):
        ys=[p['y'] for p in xs]
        return dict(n=len(xs),prior=sum(y['prior_correct'] for y in ys),hit=sum(y['hit'] or 0 for y in ys),
            published=sum(y['published'] for y in ys),up=sum(y['delta']==1 for y in ys),
            down=sum(y['delta']==-1 for y in ys),net=mean(y['delta'] for y in ys))
    return {k:one([p for p in pts if fn(p['x'])]) for k,fn in {
        'thinking':lambda x:x['thinking'],'outside':lambda x:not x['thinking'],
        'outside_box':lambda x:not x['thinking'] and x['boxes']>0,
        'late_agree':lambda x:x['thinking'] and x['elapsed']>=96 and x['agree_last_two']}.items()}
def run(s,train):
    rows=[r for p in unpack(OLD/f'collect-{s}.json.gz')['packs'] for r in p['rows']]
    tr,va=([r for r in rows if r['split']==k] for k in ('train','valid'))
    assert len(tr)==8192 and len(va)==2048
    assert not {r['id'] for r in tr}&{r['id'] for r in va}
    path=R/f'predictor-{s}.json'
    if train:
        model=fit(tr)
        if not path.exists():save(path,model)
        assert model==get(path)
    model=get(path)
    eq=unpack(R/f'equality-{s}.json.gz')
    values={a:[replay(r,eq[str(r['seed'])+':'+r['id']],a,model) for r in va] for a in RULES}
    out={}
    for a,v in values.items():
        auc,final,n,delivered=zip(*v)
        out[a]=dict(auc=mean(auc),final=sum(final),shots=sum(n),delivered=sum(delivered),
          minus_guard=paired(va,v,values['guard7']))
    print(s,[(k,round(x['auc']*100,4),x['shots'],[round(y,4) for y in x['minus_guard']['ci99375']]) for k,x in out.items()])
    return dict(train=slices(tr),valid=slices(va),policies=out)
def report(t):
    lines=['# P2-B2 · 密集轨迹离线筛选','','[协议](../../p2b2/OFFLINE.md) · [统计](offline.json)','',
           '每模型 1,024 题 × 两种子。下表按原始时间戳回放。差值为相对 guard7 的百分点。只有四个学习候选用于筛选，其他区间作描述。','',
           '|模型|策略|期望正确率|快照数|128 秒正确数|差值|99.375% CI|','|---|---|---:|---:|---:|---:|---:|']
    for s in MODELS:
        for a,x in t[s]['policies'].items():
            m=x['minus_guard'];l,h=m['ci99375']
            lines.append(f"|{s}|{a}|{x['auc']:.3%}|{x['shots']}|{x['final']}|{m['pp']:+.3f}|[{l:+.3f}, {h:+.3f}]|")
    lines+=['','学习候选通过情况为 '+str(t['qualified'])+'。','',
        'e2e 为 Qwen3-8B，r1 为 DeepSeek-R1-Distill-Llama-8B。oracle 需预知正确性。valid 已参与假设形成。快照被跳过时，后续特征仅保留该策略已接收的历史。未模拟跳过分叉后的计算干扰变化。']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    check_hashes(OLD/'collect.sha256')
    train=sys.argv[1:]==['fit']
    t={s:run(s,train) for s in MODELS}
    t['qualified']=[a for a in LEARN if all(t[s]['policies'][a]['minus_guard']['ci99375'][0]>0 for s in MODELS)]
    t['selected']=max(t['qualified'],key=lambda a:min(t[s]['policies'][a]['minus_guard']['pp'] for s in MODELS),default=None)
    p=R/'offline.json';md=R/'offline.md'
    if train and not p.exists():save(p,t)
    if train and not md.exists():md.write_text(report(t))
    assert get(p)==t and md.read_text()==report(t)
    print('PASS, selected',t['selected'])
