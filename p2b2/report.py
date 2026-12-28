"""Archive redacted per-question evidence, then independently reconstruct all summaries."""
from p2b2.core import *
from p2b2.audit import replay,labels,guard,check_hashes
from p2b2.stats import confirm,validate_trace
from p0f.analysis import compress,unpack
from p0f.archive import resource_stats
import sys

def files(part):
    out=[R/f'{part}-{s}.json.gz' for s in MODELS]+[R/f'{part}.json',R/f'{part}.md']
    assert part=='confirm'
    out.extend(R/name for name in ('gate.json','gate.sha'))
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
                validate_trace(a,x)
                assert 0<=x['natural']<=x['tokens']<=MAX_TOKENS
                assert [u[0] for u in x['events']]==sorted(u[0] for u in x['events'])
                assert all(0<=t<=LIMIT and h in (0,1) and -1<=i<len(MARKS[a]) for t,h,i in x['events'])
        expected_cells=[(j,a,len(b)) for j,b in enumerate(groups(p['rows'])) for a in order(arms,w,d,j)]
        assert expected_cells==[(c['chunk'],c['arm'],c['n']) for c in p['stats']]
        for a in arms:
            st=[c for c in p['stats'] if c['arm']==a]
            assert sum(c['charged'] for c in st)==sum(r['arms'][a]['tokens'] for r in p['rows'])
            assert sum(c['requests'] for c in st)==sum(1+sum(v[3] for v in r['arms'][a]['decisions']) for r in p['rows'])
            assert sum(c['events'] for c in st)==sum(len(r['arms'][a]['events']) for r in p['rows'])
        stats.extend(p['stats']);rows.extend(p['rows'])
    assert len(rows)==len(refs)*ROUNDS[part]
    result=confirm(rows)
    hw=resource_stats(data['samples'])
    assert hw['phases']['timed']['samples']>0
    usage={a:{k:sum(c[k] for c in stats if c['arm']==a) for k in
              ('charged','seconds','prompt','cached','cancelled_tokens','requests')} for a in arms}
    return dict(stage=s,part=part,questions=len(refs),runs=len(rows),batches=len(stats),
                timed_die_hours=sum(c['seconds'] for c in stats)/3600,
                resources=hw,window=data['window'],usage=usage,results=result)
def report(part,table):
    lines=['# P2-B2 · '+part,'','[方案](../../p2b2/PLAN.md) · [统计]('+part+'.json)','']
    for s,t in table.items():
        m=t['resources']['phases']['timed']
        name='Qwen3-8B' if s=='e2e' else 'DeepSeek-R1-Distill-Llama-8B'
        lines+=[f"## {name}",'',f"{t['questions']:,} 题，{t['runs']:,} 道次，{t['batches']:,} 个计时批次。"
         f"限时批次合计 {t['timed_die_hours']:.3f} die·h，计时阶段平均 AI Core {m['core_mean']:.1f}%，峰值 HBM {m['peak_mib']:,} MiB。",'']
        x=t['results']
        verdict='通过' if x['passed'] else '未通过'
        lines+=[f"guard7 相对 grid 的主比较{verdict}校正区间判据。",'',
         '|策略|期望正确率|128 秒答对|交付|快照数|跳过|分支计费|总计费|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for a,v in x['metrics'].items():
            lines.append(f"|{a}|{v['auc']:.3%}|{v['correct']['128']}|{v['delivered']}|{v['shots']}|{v['skipped']}|{v['branch_charge']}|{v['tokens']}|")
        lines+=['','|比较|差值，百分点|95% CI|97.5% CI|计费变化|','|---|---:|---:|---:|---:|']
        for k,v in x['contrasts'].items():
            l,h=v['ci95'];p,q=v['ci975']
            lines.append(f"|{k}|{v['delta_pp']:+.3f}|[{l:+.3f}, {h:+.3f}]|[{p:+.3f}, {q:+.3f}]|{v['token_pct']:+.2f}%|")
        v=x['metrics']['grid']['phases']['closed']
        lines+=['',f"grid 的思考结束后时点共 {v['n']} 个，快照发布后改善 {v['up']} 次、损害 {v['down']} 次。",'',
                '### 探索性发布规则回放','',
                'integer 只过滤快照中的非整数格式，drop 只丢弃思考外快照。自然发布、原时间和计算量保持不变。','',
                '|比较|差值，百分点|95% CI|','|---|---:|---:|']
        for k,v in x['replay']['contrasts'].items():
            lo,hi=v['ci95']
            lines.append(f"|{k}|{v['delta_pp']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
        lines+=['','按题整簇重抽保留三个种子。仅两模型的 guard7 对 grid 使用 97.5% 区间判断。区间跨零不能断言等价。','']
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
    assert report(part,table)==(R/f'{part}.md').read_text()
    print('VERIFIED',part,{s:t['batches'] for s,t in table.items()})
if __name__=='__main__':
    mode,part=sys.argv[1:]
    assert mode in ('export','verify') and part=='confirm'
    check_hashes(R/'frozen.sha256')
    if mode=='export':archive(part)
    verify(part)
