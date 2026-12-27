"""All public metrics can be reproduced from answer-free scored event records."""
from p1.audit import *
from p1.sensitivity import integrate,replay as sensitivity
from p0f.analysis import compare,compress,unpack
from p0f.archive import resource_stats
from statistics import mean
from collections import defaultdict
import numpy as np

def clustered(pairs):
    by_id=defaultdict(list)
    for k,v in pairs:by_id[k].append(v)
    assert all(len(v)==3 for v in by_id.values())
    x=np.array([mean(v) for v in by_id.values()])
    rng=np.random.default_rng(825423);samples=[]
    for i in range(100):
        samples.extend(100*x[rng.integers(len(x),size=(100,len(x)))].mean(axis=1))
    return dict(delta_pp=100*float(x.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                simultaneous=np.percentile(samples,[2.5/3,100-2.5/3]).tolist())
def summary(s,rows):
    hi=WINDOW[s];lo=0 if s=='e2e' else 2
    arms=[a for a in PLAN[s] if not a.startswith(('cal','cut_'))]
    active=[r for r in rows if r['arms']]
    def one(r,a,end):
        return integrate(r['arms'][a]['events'],lo,end) if r['arms'] else r['initial']
    def hit(r,a,t):
        return (at(r['arms'][a]['events'],t)==1) if r['arms'] else bool(r['initial'])
    def effect(a,b,end):
        z=[(r['id'],one(r,a,end)-one(r,b,end)) for r in rows]
        return dict(clustered(z),seeds=[100*mean(t[1] for t,r in zip(z,rows) if r['seed']==w) for w in range(3)])
    times=[t for t in (16,32,64,96,128,200,256) if t<=hi]
    metrics={}
    for a in PLAN[s]:
        p=dict(tokens=sum(r['arms'][a]['tokens'] for r in active),natural=sum(r['arms'][a]['natural'] for r in active),
               delivered=sum(bool(r['arms'][a]['events']) for r in active),
               final=sum(hit(r,a,hi) for r in rows))
        if a in arms:
            p['auc']=mean(one(r,a,hi) for r in rows)
            p['correct']=[sum(hit(r,a,t) for r in rows) for t in times]
            p['natural_answers']=[sum(any(ts<=t and i<0 for ts,v,i in r['arms'][a]['events']) for r in active) for t in times]
        metrics[a]=p
    pairs=[('progress','once'),('progress','stale')]
    if 'mid' in arms:pairs.append(('progress','mid'))
    contrasts={a+'-'+b:effect(a,b,hi) for a,b in pairs}
    if s=='long':
        for end in (64,128):contrasts[f'progress-once@{end}']=effect('progress','once',end)
    if s=='r1':pairs+= [('cut_progress','cut_once'),('progress','cal64')]
    paired={}
    for a,b in pairs:
        paired[a+'-'+b]=[compare([hit(r,a,hi) for r in rows if r['seed']==w],
            [hit(r,b,hi) for r in rows if r['seed']==w]) for w in range(3)]
    return dict(n=len(rows),trigger=len(active),times=times,metrics=metrics,contrasts=contrasts,paired=paired)
def project(s,table):
    m={x['id']:x for x in get(G/'manifest.json')['rows']}
    packs=table['packs'];rows=[];cells=[]
    assert len(packs)==24
    order=[k for k in get(G/'manifest.json')['order'] if s=='r1' or m[k]['source']!='olympiadbench']
    for (w,d),p in zip(((w,d) for w in range(3) for d in DIES),packs,strict=True):
        assert (s,w,d)==(p['stage'],p['w'],p['d'])
        assert [r['id'] for r in p['rows']]==order[(d-8+3*w)%8::8]
        for r in p['rows']:
            assert r['seed']==w and r['source']==m[r['id']]['source'] and r['initial'] in (0,1)
            if not r['arms']:assert s!='e2e';continue
            assert not r['initial'] and set(r['arms'])==set(PLAN[s])
            for a,x in r['arms'].items():
                assert 0<=x['natural']<=x['tokens']<=CAP[s]
                assert all(0<=t<=WINDOW[s] and h in (0,1) for t,h,i in x['events'])
        for a in PLAN[s]:
            stats=[v for v in p['stats'] if v['arm']==a]
            assert sum(v['n'] for v in stats)==sum(bool(x['arms']) for x in p['rows'])
            assert sum(v['charged'] for v in stats)==sum(x['arms'][a]['tokens'] for x in p['rows'] if x['arms'])
        rows.extend(p['rows']);cells.extend(v for v in p['stats'] if v['arm']!='initial')
    assert len(rows)==len(order)*3
    groups={'clean':[r for r in rows if m[r['id']]['fresh']],'full':rows}
    for src in sorted({r['source'] for r in rows}):groups[src]=[r for r in rows if r['source']==src]
    result={key:summary(s,v) for key,v in groups.items()}
    return dict(stage=s,complete=True,first=len(rows),batches=len(cells),requests=sum(c['requests'] for c in cells),
                groups=result,hardware=resource_stats(table['samples']),window=table['window'],
                passed=result['clean']['contrasts']['progress-once']['simultaneous'][0]>0)
def report(t):
    s=t['stage'];clean=t['groups']['clean']
    verdict='通过' if t['passed'] else '未通过'
    lines=[f'# P1 · {s} 复核','',f"[协议](../../p1/PLAN.md) · [统计]({s}.json) · [逐题事件]({s}.json.gz)",'',
       f"共 {t['first']:,} 道次、{t['batches']:,} 个限时批次、{t['requests']:,} 条请求。主比较{verdict}三组 Bonferroni 同时区间判据。复用 P0-G 样本，不构成新的独立验证。",'',
       '|集合|题号|触发道次|once|progress|差值与 95% 区间，百分点|','|---|---:|---:|---:|---:|---:|']
    for k,v in t['groups'].items():
        x=v['metrics'];c=v['contrasts']['progress-once'];lo,hi=c['ci95']
        lines.append(f"|{k}|{v['n']//3}|{v['trigger']}|{x['once']['auc']:.3%}|{x['progress']['auc']:.3%}|{c['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]|")
    lines+=['','主比较按去重后全部题目计分，未触发记录保留首轮结果。分来源表使用原始分母。','',
        '|去重策略差|差值|98.33% 区间|各轮差值，百分点|','|---|---:|---:|---|']
    for k,z in clean['contrasts'].items():
        l,h=z['simultaneous']
        lines.append(f"|{k}|{z['delta_pp']:+.3f}|[{l:+.3f}, {h:+.3f}]|"+' / '.join(f'{v:+.3f}' for v in z['seeds'])+'|')
    lines+=['','|策略|截止答对道次|自然 token|计费 token|','|---|---:|---:|---:|']
    for a,v in clean['metrics'].items():lines.append(f"|{a}|{v['final']}|{v['natural']:,}|{v['tokens']:,}|")
    m=clean['metrics']
    if m['once']['tokens']:
        ratio=m['progress']['tokens']/m['once']['tokens']-1
        lines+=['',f"周期刷新相对单次快照的计费 token 变化为 {ratio:+.2%}。自然解码量变化也会影响净差，不能将净差视为分支自身开销。"]
    lines+=['','端到端组包含分词和预填充，两阶段组的首轮与重放单独处理。时钟起点不同，跨组不可直接比较数值。每个种子按题配对，重抽时整簇保留三个种子。仅三组主比较使用同时区间作判断。','',
        f"正式阶段采样估算 {t['hardware']['sampled_die_hours']:.3f} die·h。"]
    for k,v in t['hardware']['phases'].items():lines.append(f"- {k} 平均 AI Core {v['core_mean']:.1f}%，峰值 HBM {v['peak_mib']:,} MiB。")
    return '\n'.join(lines)+'\n'
def files(s):
    return [R/f'{s}{v}' for v in ('.json.gz','.json','.md','-gate.json')]+([R/'llama.sha256'] if s=='r1' else [])
def export(s):
    assert s in PLAN
    check_hashes(R/'engine.sha256');check_hashes(R/'frozen.sha256');check_hashes(DATA/'data.sha256')
    gate(s)
    y={k:canonical(v) for k,v in get(DATA/'labels.json').items()}
    assert all(y.values())
    window=get(RAW/s/'window.json')
    samples=[json.loads(z) for z in (R/'devices.jsonl').read_text().splitlines() if z.strip()]
    packs=[]
    for w in range(3):
        for d in DIES:
            packs.append(replay(s,w,d,y))
            print('validated',s,w,d,flush=True)
    data=dict(packs=packs,window=window,samples=[x for x in samples if window['start']<=x['time']<=window['end']])
    compress(R/f'{s}.json.gz',data)
    t=project(s,data)
    save(R/f'{s}.json',t)
    (R/f'{s}.md').write_text(report(t))
    (R/f'{s}.sha256').write_text(''.join(checksum(p)+'  '+str(p)+'\n' for p in files(s)))
def verify(s):
    check_hashes(R/'engine.sha256');check_hashes(R/'frozen.sha256');check_hashes(R/f'{s}.sha256')
    data=unpack(R/f'{s}.json.gz')
    t=project(s,data)
    assert get(R/f'{s}.json')==t
    assert report(t)==(R/f'{s}.md').read_text()
    print('PASS',s,t['first'],t['batches'],t['requests'])
if __name__=='__main__':
    if sys.argv[1]=='export':export(sys.argv[2])
    if sys.argv[1]=='sensitivity':
        assert get(R/'sensitivity.json')['effects']==sensitivity(unpack(R/'sensitivity.json.gz'))
        print('PASS sensitivity')
    else:verify(sys.argv[2])
