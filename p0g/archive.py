"""Replay sealed raw traces locally; publish only timing, cost and correctness."""
from p0g.check import *
from p0g.score import canonical,summary,LIVE
from p0f.analysis import compress,unpack,at
from p0f.archive import resource_stats
import json,sys
from statistics import mean

def replay(w,d,qs,ys,manifest):
    root=folder(w,d)
    def read(f):
        assert verified(root/f)
        return get(root/f)
    meta=read('complete.json')
    batch=panel(qs,w,d)
    files=[];rows={};stats=[]
    for i,start in enumerate(range(0,len(batch),48)):
        f=f'initial{i}.json';files.append(f);z=read(f)
        initial_check(z,batch[start:start+48],w,d,i)
        rows.update(z['rows'])
        stats.append(dict(arm='initial',seconds=z['seconds'],n=len(z['rows']),peak=z['peak']))
    gs=groups(rows)
    assert (meta['block'],meta['die'],meta['n'],meta['chunks'],meta['trigger'])==(w,d,len(batch),len(gs),sum(map(len,gs)))
    y={k:canonical(ys[k]) for k in rows}
    assert all(y.values())
    records={k:dict(id=k,seed=w,die=d,source=manifest[k]['source'],fresh=manifest[k]['fresh'],
              initial=int(canonical(v['parsed'])==y[k]),gold=1,initial_n=len(v['tokens']),
              trigger=v['finish']=='length' and v['parsed'] is None,thinking=bool(suffix(v['text'])[0]==CLOSE),
              arms={}) for k,v in rows.items()}
    for j,b in enumerate(gs):
        for a in arms(w,d,j):
            f=f'{j}-{a}.json';files.append(f)
            z=read(f)
            counters=validate(z,b,w,d,j,a)
            part={k:dict(events=[],tokens=0,natural=0) for k in b}
            req=z['requests']
            for ts,rid,n,pred in z['events']:
                r=req[rid];k=r['k']
                part[k]['events'].append([ts,int(canonical(pred)==y[k]),r['index']])
            for r in req.values():
                k=r['k'];cnt=len(r['tokens'])
                if r['index']<0:part[k]['natural']+=cnt
                else:
                    delta=r['prompt']-len(b[k]['tokens'])-len(b[k]['prompt'])-r['prefix_n']
                    assert delta in (4,5)
                    cnt+=delta
                part[k]['tokens']+=cnt
            assert sum(x['tokens'] for x in part.values())==counters['tokens']
            for k,item in part.items():
                assert item['tokens']<=2048
                last=at(item['events'],z['limit'])
                assert last==(int(canonical(z['final'][k])==y[k]) if k in z['final'] else None)
                records[k]['arms'][a]=item
            stats.append(dict(arm=a,chunk=j,n=len(b),seconds=z['seconds'],deadline=z['limit'],prewarm=z['prewarm'],
                 requests=len(req),tokens=counters['tokens'],peak=z['peak'],counts=counters['counts'],
                 prompt=sum(v['prompt'] for v in req.values()),cached=sum(v['cached'] or 0 for v in req.values()),
                 late=sum(z['steps'][i]>z['limit'] for v in req.values() for i in ticks_of(v)),
                 schedule=[m['t'] for m in z['marks']]))
    assert files==meta['files']
    return dict(d=d,w=w,rows=list(records.values()),stats=stats,hashes={f:checksum(root/f) for f in files+['complete.json']})

def project(data):
    m=get(G/'manifest.json')
    expected={x['id']:x for x in m['rows']}
    rows=[];req=timed=0
    assert len(data['packs'])==24
    for (w,d),pack in zip(((w,d) for w in range(3) for d in DIES),data['packs'],strict=True):
        assert (pack['w'],pack['d'])==(w,d)
        assert [x['id'] for x in pack['rows']]==[k for i,k in enumerate(m['order']) if (i-3*w)%8==d-8]
        for r in pack['rows']:
            k=r['id']
            assert r['fresh']==expected[k]['fresh'] and r['source']==expected[k]['source']
            assert (r['seed'],r['die'],r['gold'])==(w,d,1)
            assert set(r['arms'])==(set(PLAN) if r['trigger'] else set())
            assert not r['trigger'] or (r['initial']==0 and r['initial_n']==2048)
            for a,arm in r['arms'].items():
                assert 0<=arm['natural']<=arm['tokens']<=2048
                assert all(0<=t<=budget(a) and p in (0,1) for t,p,i in arm['events'])
        rows+=pack['rows']
        cells=[z for z in pack['stats'] if z['arm']!='initial']
        req+=sum(x['requests'] for x in cells);timed+=len(cells)
        for a in PLAN:
            assert sum(r['arms'][a]['tokens'] for r in pack['rows'] if r['trigger'])==sum(z['tokens'] for z in cells if z['arm']==a)
    assert len(rows)==len(expected)*3==len({(r['id'],r['seed']) for r in rows})
    groups={'clean':[r for r in rows if r['fresh']],'full':rows}
    for source in sorted(m['counts']):groups[source]=[r for r in rows if r['source']==source]
    t={k:summary(v) for k,v in groups.items()}
    return dict(complete=True,first=len(rows),batches=timed,requests=req,groups=t,
       passed=t['clean']['effects']['progress-once']['all']['ci_pp'][0]>0,
       hardware=resource_stats(data['samples']),window=data['window'])
def report(t):
    verdict='通过' if t['passed'] else '未通过'
    s=['# P0-G · 官方题集限时交付实验','',
       '[冻结方案](../../p0g/PLAN.md) · [统计](summary.json) · [题目索引](manifest.json) · [逐题计分事件](events.json.gz)','',
       f"主比较{verdict}。共 {t['first']:,} 次首轮，{t['batches']:,} 个限时批次，{t['requests']:,} 条补救请求。", '',
       '主指标按去重后全部题目计算。配对单位是题号，三次采样整簇重抽 10,000 次。各来源使用原始分母，属探索比较。使用框内规范化精确匹配，不能直接和官方榜单分数比较。','',
       '|集合|题号|首轮答对 / 道次|触发|单次初答后续写|周期刷新|差值及 95% 区间，百分点|','|---|---:|---:|---:|---:|---:|---:|']
    for name,x in t['groups'].items():
        if not x['trigger']:continue
        a=x['arms'];v=x['effects']['progress-once']['all'];lo,hi=v['ci_pp']
        s.append(f"|{name}|{x['ids']}|{x['initial']}/{x['n']}|{x['trigger']}|{a['once']['all_auc']:.3%}|{a['progress']['all_auc']:.3%}|{v['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]|")
    g=t['groups']['clean'];a=g['arms']
    s+=['','## 去重后策略比较','',
        '表中秒数列只统计触发样本的答对次数。追加计费包含短答提示、短答、自然生成和截止后在途输出，热缓存重放单列。','',
        '|策略|全体期望正确率|触发期望正确率|16 秒|32 秒|64 秒|追加 token|自然 token|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in LIVE:
        z=a[k]
        s.append(f"|{k}|{z['all_auc']:.3%}|{z['auc']:.3%}|{z['correct'][2]}|{z['correct'][4]}|{z['correct'][6]}|{z['charged']:,}|{z['natural']:,}|")
    s+=['','|期限|无预警周期刷新|提前 3.5 秒收尾|初答并提前 1.5 秒收尾|','|---|---:|---:|---:|']
    for i,v in enumerate((16,32,64)):
        s.append(f"|{v} 秒|{a['progress']['correct'][2+2*i]}|{a['known'+str(v)]['final']}|{a['cal'+str(v)]['final']}|")
    s+=['',f"真实随机中断的触发样本中，周期刷新答对 {a['cut_progress']['final']} 次，单次初答后续写答对 {a['cut_once']['final']} 次。",'',
        '|策略差|全体差值，百分点|95% 区间|三个种子|','|---|---:|---:|---:|']
    for key,v in g['effects'].items():
        x=v['all'];lo,hi=x['ci_pp']
        s.append(f"|{key}|{x['delta_pp']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|"+' / '.join(f'{z:+.3f}' for z in v['seeds'])+'|')
    h=t['hardware']
    s+=['','## 资源与限制','',f"正式阶段遥测约 {h['sampled_die_hours']:.3f} die·h，超过 30 秒的缺采区间未计入。"]
    for k,v in h['phases'].items():
        s.append(f"- {k} 阶段平均 AI Core {v['core_mean']:.1f}%，峰值 HBM {v['peak_mib']:,} MiB。")
    s+=['','只检验此模型和热缓存场景。分组并发可能改变自然续写。长答案可能超出快照长度，符号等价表达可能被判错。已知期限收尾有两个因素同时改变。单次通过与否不决定其他模型的效果。']
    return '\n'.join(s)+'\n'

def export():
    for name in ('dev.sha256','frozen.sha256','official/data.sha256'):check_hashes(G/name)
    qs=get(DATA/'questions.json');ys=get(DATA/'labels.json')
    manifest={x['id']:x for x in get(G/'manifest.json')['rows']}
    packs=[]
    for w in range(3):
        for d in DIES:
            packs.append(replay(w,d,qs,ys,manifest))
            print('validated',w,d,flush=True)
    window=get(DATA/'window.json')
    samples=[json.loads(s) for s in (G/'devices.jsonl').read_text().splitlines() if s.strip()]
    data=dict(packs=packs,window=window,samples=[x for x in samples if window['start']<=x['time']<=window['end']])
    compress(G/'events.json.gz',data)
    t=project(data)
    save(G/'summary.json',t)
    (G/'REPORT.md').write_text(report(t))
    files=sorted([x for x in G.iterdir() if x.is_file() and x.name in ('REPORT.md','events.json.gz','summary.json','gate.json','gate.sha','manifest.json','dev.sha256','frozen.sha256')]+[p for p in Path('p0g').iterdir() if p.suffix in ('.py','.sh','.md')])
    (G/'SHA256SUMS').write_text(''.join(checksum(p)+'  '+str(p)+'\n' for p in files))
def verify():
    for name in ('dev.sha256','frozen.sha256','SHA256SUMS'):check_hashes(G/name)
    t=project(unpack(G/'events.json.gz'))
    assert get(G/'summary.json')==t and (G/'REPORT.md').read_text()==report(t)
    print('PASS',t['first'],t['batches'],t['requests'])
if __name__=='__main__':
    if sys.argv[1:]==['export']:export()
    verify()
