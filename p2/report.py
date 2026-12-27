"""Archive redacted per-question evidence, then independently reconstruct all summaries."""
from p2.core import *
from p2.audit import replay,labels,guard,check_hashes
from p2.stats import choose,confirm,collection
from p0f.analysis import compress,unpack
from p0f.archive import resource_stats
import sys

def files(part):
    out=[R/f'{part}-{s}.json.gz' for s in MODELS]+[R/f'{part}.json',R/f'{part}.md']
    if part=='dev':out.extend(R/name for name in ('selection.json','selection.sha','gate.json','gate.sha'))
    return out
def project(s,part,data):
    meta=get(R/'manifest.json')['splits']
    refs=[(k,src,name) for name in splits(part) for k,src,_ in meta[name]['order']]
    assert len(set(k for k,_,_ in refs))==len(refs)
    stats=[];rows=[]
    arms=schedule(s,part)
    expected=((w,d) for w in range(ROUNDS[part]) for d in DIES)
    for (w,d),p in zip(expected,data['packs'],strict=True):
        assert (s,part,w,d)==(p['stage'],p['part'],p['w'],p['d'])
        assert [(r['id'],r['source'],r['split']) for r in p['rows']]==refs[(d-8+3*w)%8::8]
        for r in p['rows']:
            assert r['seed']==w and set(r['arms'])==set(arms)
            for a,x in r['arms'].items():
                assert 0<=x['natural']<=x['tokens']<=MAX_TOKENS
                assert [u[0] for u in x['events']]==sorted(u[0] for u in x['events'])
                assert all(0<=t<=LIMIT and h in (0,1) and -1<=i<len(MARKS[a]) for t,h,i in x['events'])
        expected_cells=[(j,a,len(b)) for j,b in enumerate(groups(p['rows'])) for a in order(arms,w,d,j)]
        assert expected_cells==[(c['chunk'],c['arm'],c['n']) for c in p['stats']]
        for a in arms:
            st=[c for c in p['stats'] if c['arm']==a]
            assert sum(c['charged'] for c in st)==sum(r['arms'][a]['tokens'] for r in p['rows'])
            assert sum(c['events'] for c in st)==sum(len(r['arms'][a]['events']) for r in p['rows'])
        stats.extend(p['stats']);rows.extend(p['rows'])
    assert len(rows)==len(refs)*ROUNDS[part]
    if part=='dev':result=choose(rows)
    elif part=='confirm':result=confirm(rows,get(R/'selection.json')[s])
    else:result=collection(rows)
    hw=resource_stats(data['samples'])
    assert hw['phases']['timed']['samples']>0
    usage={a:{k:sum(c[k] for c in stats if c['arm']==a) for k in
              ('charged','seconds','prompt','cached','cancelled_tokens','requests')} for a in arms}
    return dict(stage=s,part=part,questions=len(refs),runs=len(rows),batches=len(stats),
                timed_die_hours=sum(c['seconds'] for c in stats)/3600,
                resources=hw,window=data['window'],usage=usage,results=result)
def report(part,table):
    lines=['# P2 · '+part,'','[方案](../../p2/PLAN.md) · [统计]('+part+'.json)','']
    for s,t in table.items():
        m=t['resources']['phases']['timed']
        name='Qwen3-8B' if s=='e2e' else 'DeepSeek-R1-Distill-Llama-8B'
        lines+=[f"## {name}",'',f"{t['questions']:,} 题，{t['runs']:,} 道次，{t['batches']:,} 个计时批次。"
         f"限时批次合计 {t['timed_die_hours']:.3f} die·h，计时阶段平均 AI Core {m['core_mean']:.1f}%，峰值 HBM {m['peak_mib']:,} MiB。",'']
        x=t['results']
        if part=='dev':
            lines+=[f"实测单次选中 {MARKS[x['single']][0]} 秒。密集轨迹回放选中两次 {MARKS[x['pair']]} 秒。确认阶段均重新实跑。",'']
        elif part=='confirm':
            result='通过' if x['passed'] else '未通过'
            lines+=[f"主比较 progress 对 {x['primary']} {result}校正区间判据。双次对照为 {x['secondary_pair']}。",'',
             '|策略|期望正确率|128 秒答对|交付|主干 token|计费 token|','|---|---:|---:|---:|---:|---:|']
            for a,v in x['metrics'].items():
                lines.append(f"|{a}|{v['auc']:.3%}|{v['correct']['128']}|{v['delivered']}|{v['natural']}|{v['tokens']}|")
            lines+=['','|progress 减去|差值，百分点|95% CI|97.5% CI|计费变化|','|---|---:|---:|---:|---:|']
            for a,v in x['progress_minus'].items():
                l,h=v['ci95'];p,q=v['ci975']
                lines.append(f"|{a}|{v['delta_pp']:+.3f}|[{l:+.3f}, {h:+.3f}]|[{p:+.3f}, {q:+.3f}]|{v['token_delta_pct']:+.2f}%|")
            lines+=['','按题整簇重抽保留三个种子。仅两模型的主比较使用 97.5% 区间判定。未通过不能断言等价。','']
        else:
            for k,v in x.items():
                lines.append(f"- {k} 共 {v['ids']} 题，{v['decisions']} 个决策点，发布 {v['published']} 次，改善 {v['improvements']} 次，损害 {v['harms']} 次。")
            lines+=['','改进标签只描述密集轨迹中该快照相对当前答案的变化。没有估计省去快照的实际加速。','']
    return '\n'.join(lines)
def archive(part):
    guard(part)
    y=labels(part)
    table={}
    for s in MODELS:
        packs=[]
        for w in range(ROUNDS[part]):
            for d in DIES:
                packs.append(replay(s,part,w,d,y))
                print('raw validated',part,s,w,d,flush=True)
        window=get(RAW/part/s/'window.json')
        samples=[json.loads(z) for z in (R/'devices.jsonl').read_text().splitlines() if z.strip()]
        data=dict(packs=packs,window=window,samples=[x for x in samples if window['start']<=x['time']<=window['end']])
        table[s]=project(s,part,data)
        path=R/f'{part}-{s}.json.gz'
        if not path.exists():compress(path,data)
        assert unpack(path)==data
    if part=='dev':
        out=R/'selection.json'
        choice={s:table[s]['results'] for s in MODELS}
        if not out.exists():sealed(out,choice)
        assert verified(out) and get(out)==choice
    p=R/f'{part}.json'
    if not p.exists():save(p,table)
    assert table==get(p)
    md=R/f'{part}.md'
    if not md.exists():md.write_text(report(part,table))
    assert md.read_text()==report(part,table)
    digest=''.join(checksum(p)+'  '+str(p)+'\n' for p in files(part))
    file=R/f'{part}.sha256'
    if not file.exists():file.write_text(digest)
    assert file.read_text()==digest

def verify(part):
    check_hashes(R/f'{part}.sha256')
    table={s:project(s,part,unpack(R/f'{part}-{s}.json.gz')) for s in MODELS}
    assert table==get(R/f'{part}.json')
    if part=='dev':
        assert get(R/'selection.json')=={s:table[s]['results'] for s in MODELS}
    assert report(part,table)==(R/f'{part}.md').read_text()
    print('VERIFIED',part,{s:t['batches'] for s,t in table.items()})
if __name__=='__main__':
    mode,part=sys.argv[1:]
    assert mode in ('export','verify') and part in ('dev','confirm','collect')
    check_hashes(R/'frozen.sha256')
    if mode=='export':archive(part)
    for name in ('dev','confirm','collect'):
        verify(name)
        if name==part:break
