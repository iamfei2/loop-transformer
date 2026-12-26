"""Validate and compress each complete block. Separate immutable data from live status."""
import datetime,os,sys,zipfile,re
from pathlib import Path
from p0f.analysis import *
from p0f.check import check_hashes,verify_dataset
ARCH=F/'archive'
def raw_name(w,d):return ARCH/f'b{w:02d}-d{d}.zip'
def score_name(w,d):return ARCH/f'b{w:02d}-d{d}.json.gz'
def safe(p):
    if p.resolve()!=Path.cwd()/p or p.is_absolute():raise ValueError(p)
    return p
def from_zip(path,w,d,qs,y):
    with zipfile.ZipFile(safe(path)) as z:
        names=z.namelist()
        index=json.loads(z.read('index.json'))
        assert names==list(index)+['index.json']
        def read(name):
            data=z.read(name)
            assert hashlib.sha256(data).hexdigest()==index[name],name
            return json.loads(data)
        complete=read('complete.json')
        assert complete['files']+['complete.json']==list(index)
        return block_score(w,d,qs,y,read)
def pack(w,d,qs,y):
    r=folder(w,d);target=raw_name(w,d);scores=score_name(w,d)
    if target.exists() and scores.exists():return
    if not verified(r/'complete.json'):return
    meta=get(r/'complete.json')
    files=meta['files']+['complete.json']
    assert all(re.fullmatch(r'(initial[01]|complete|[0-9]-[a-z0-9_]+)\.json',f) for f in files)
    idx={}
    tmp=target.with_suffix('.part')
    with zipfile.ZipFile(safe(tmp),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in files:
            p=r/f
            assert verified(p)
            b=p.read_bytes()
            idx[f]=hashlib.sha256(b).hexdigest()
            assert idx[f]==p.with_suffix('.sha').read_text().strip()
            z.writestr(f,b)
        z.writestr('index.json',json.dumps(idx))
    table=from_zip(tmp,w,d,qs,y)
    if not target.exists():tmp.rename(target)
    else:
        assert table==from_zip(target,w,d,qs,y)
        tmp.unlink()
    compress(scores,table)
    assert json.loads(json.dumps(table))==unpack(scores)
    print('validated archive',w,d,len(files),target.stat().st_size,flush=True)

def rows_to_process():
    return [(w,d) for w in range(18) for d in DIES if (folder(w,d)/'complete.sha').is_file()]
def done():
    return [w for w in range(18) if all(score_name(w,d).is_file() and raw_name(w,d).is_file() for d in DIES)]

def resource_stats(samples):
    assert samples and all(set(x['dies'])<=set(map(str,DIES)) for x in samples)
    assert all(0<=x['core']<=100 and 0<=x['hbm']<=65536 for row in samples for x in row['dies'].values())
    parts={}
    for name in ('initial','timed'):
        v=[x for r in samples for x in r['dies'].values() if x['phase']==name]
        if v:parts[name]=dict(samples=len(v),core_mean=mean(x['core'] for x in v),
            peak_mib=max(x['hbm'] for x in v),max_temp=max(x['temp'] for x in v))
    gaps=[];busy=0.
    for left,right in zip(samples,samples[1:]):
        dt=right['time']-left['time']
        if dt<=0 or dt>30:gaps.append(dt);continue
        busy+=dt*sum(x['phase'] in ('bootstrap','smoke','load','initial','verified','timed') for x in left['dies'].values())
    return dict(phases=parts,sampled_die_hours=busy/3600,excluded_gaps=gaps)
def hardware(t):
    assert [row['die'] for row in t['preflight']]==list(DIES)
    from p0d.verify import integer
    assert all(integer(row['answer'])=='42' for row in t['preflight'])
    assert len(t['smoke'])==len(DIES)
    for row in t['smoke']:
        assert len(row['marks'])>=2 and max(row['busy'])>3
        assert any(r['index']>0 and r['prefix_n']>0 and r['cached']>0 for r in row['requests'].values())
    return resource_stats(t['samples'])

def build(blocks,verify=False,boot=True):
    assert blocks and blocks==sorted(set(blocks)) and set(blocks)<=set(range(18))
    data=[]
    if verify:
        check_hashes(F/'pre.sha256');check_hashes(F/'engine.sha256')
        qs=get(F/'questions.json');y=get(F/'labels.json')
    for w in blocks:
        for d in DIES:
            p=unpack(score_name(w,d))
            assert p['d']==d and p['w']==w
            if verify:
                evidence=from_zip(raw_name(w,d),w,d,qs,y)
                assert json.loads(json.dumps(evidence))==p,(w,d)
            data.append(p)
    out=dict(blocks=blocks,expected_blocks=18,complete=blocks==list(range(18)),sources={},times=TIMES,
             first=len(data)*192,batches=sum(len(p['stats']) for p in data),
             requests=sum(a['requests'] for p in data for a in p['stats']))
    for name in dict.fromkeys(SOURCES):
        group=[p for p in data if SOURCES[p['w']%6]==name]
        if not group:continue
        full=name=='olympiads' and len(group)==96
        out['sources'][name]=summarize(group,full,bootstrap=boot)
    return out

def text_report(t):
    lines=['# P0-F · 未知截止时间下的在线答案刷新','',
        '[协议](../../p0f/PLAN.md) · [复核方法](../../p0f/README.md) · [完整统计](summary.json) · [校验表](SHA256SUMS)','',
        f"共完成 {len(t['blocks'])}/18 个整块，{t['first']:,} 次首轮生成、{t['batches']:,} 个限时批次、{t['requests']:,} 条补救请求。"]
    if not t['complete']:lines+=['','**阶段归档。** 只包含所有 die 均已通过核验的整块，未满三种子的比较仅作描述。']
    lines+=['','主比较在 olympiads 上按每次触发的真实发布时间，对 2–64 秒均匀截止积分。相同题号的各次采样作为一个簇做 10,000 次配对 bootstrap。列中答对数仅统计触发记录，各截止点来自同一实卡轨迹。直接续写和刷新期间，流式自然答案一经解析即可发布。只有已发布答案得分。']
    for name,z in t['sources'].items():
        if not z['eligible']:continue
        primary=z['contrasts']['progress-once'];lo,hi=primary['ci_pp']
        verdict={None:'探索性或阶段结果',True:'主比较通过',False:'主比较未通过'}[primary['passed']]
        lines+=['',f'## {name}','',
          f"首轮答对 {z['initial']:,}/{z['n']:,}，另有 {z['eligible']:,} 条未解析且触顶的记录进入补救。{verdict}。周期刷新相对单次初答的期望正确率差为 {primary['delta_pp']:+.3f} 个百分点，按题配对 95% 区间 [{lo:+.3f}, {hi:+.3f}]，折算全体为 {primary['all_pp']:+.3f} 个百分点。涉及 {primary['ids']:,} 个不同触发题号。",'',
          '|策略|期望正确率|2 秒|8 秒|16 秒|24 秒|32 秒|48 秒|64 秒|追加计费 token|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in BASES:
            x=z['arms'][arm]
            lines.append('|'+arm+f"|{x['auc']:.3%}|"+'|'.join(map(str,x['correct']))+f"|{x['charged']:,}|")
        lines+=['','selective 使用 progress 同一份事件，费用只计算一次。cold 两组把前缀预填充放在时钟内。其余热缓存组单列预热时间。','',
                '|已知截止|仅初答再续写|周期刷新|知情收尾|追回差距|','|---|---:|---:|---:|---:|']
        for ts,c in z['known'].items():
            ratio='未定义' if c['recovered'] is None else format(c['recovered'],'.2%')
            lines.append(f"|{ts} 秒|{c['once']}|{c['progress']}|{c['known']}|{ratio}|")
        lines+=['',f"硬中断实测中，单次初答组答对 {z['arms']['cut_once']['final_correct']} 条，周期刷新组答对 {z['arms']['cut_progress']['final_correct']} 条。按同一 die 和小批配对，计费包含截止后在途迭代返回的 token。",'',
                '|策略差|期望正确率差，百分点|95% 区间|','|---|---:|---:|']
        for key,val in z['contrasts'].items():
            lines.append(f"|{key}|{val['delta_pp']:+.3f}|[{val['ci_pp'][0]:+.3f}, {val['ci_pp'][1]:+.3f}]|")
        lines+=['','|采样轮次|触发记录|期望正确率差，百分点|64 秒胜 / 平 / 负|精确 p|','|---|---:|---:|---:|---:|']
        for seed,c in z['by_seed'].items():
            x=c['at64']
            lines.append(f"|{int(seed)+1}|{c['n']}|{c['delta_pp']:+.3f}|{x['win']} / {x['tie']} / {x['loss']}|{x['exact_p']:.5g}|")
        lines+=['','周期刷新组内的发布事件按来源统计。同题可多次更新，持平包括对错状态相同的所有更新。该表不估计各次刷新相对其他策略的因果效应。','',
            '|来源|首次答对|首次答错|错转对|对转错|持平|','|---|---:|---:|---:|---:|---:|']
        for key in ('short_0','short_12','short_28','short_48','natural'):
            c=z['progress_changes'].get(key,{})
            lines.append('|'+key+'|'+'|'.join(str(c.get(col,0)) for col in ('new_right','new_wrong','repair','harm','unchanged'))+'|')
    lines+=['','## 解读边界','',
        '单一模型、单机和训练划分的筛选题。未打开官方测试集。预热不包含在热缓存时钟里。已知期限对照可提前收尾，不能视为数学上界。批次、缓存和调度会影响采样数值，同种子不保证自然轨迹逐 token 相同。迁移、冷启动、硬中断、各种刷新间隔和选择性更新均为探索性结果。没有外部验证器，也未检验推理过程正确性。']
    if 'hardware' in t:
        h=t['hardware']
        lines+=['',f"按遥测估计 {h['sampled_die_hours']:.3f} die·h，跳过超过 30 秒的缺采区间。"]
        for k,v in h['phases'].items():
            lines.append(f"- {k} 阶段 AI Core 均值 {v['core_mean']:.1f}%，峰值 HBM {v['peak_mib']:,} MiB，最高温度 {v['max_temp']}℃。")
    return '\n'.join(lines)+'\n'

def files(blocks):
    fixed=[p for p in F.iterdir() if p.is_file() and p.name in
        ('engine.sha256','pre.sha256','questions.json','labels.json','manifest.json','window.json','summary.json','REPORT.md','telemetry.json.gz')]
    return sorted(fixed+[p for w in blocks for d in DIES for p in [raw_name(w,d),score_name(w,d)]]+
                  list(Path('p0f').glob('*.py'))+list(Path('p0f').glob('*.sh'))+list(Path('p0f').glob('*.md')))

def export(blocks):
    tab=build(blocks)
    if tab['complete']:
        assert all(verified(F/f'{phase}-{d}.json') for d in DIES for phase in ('preflight','live-smoke'))
        telemetry=dict(samples=[json.loads(x) for x in (F/'devices.jsonl').read_text().splitlines() if x.strip()],
            preflight=[get(F/f'preflight-{d}.json') for d in DIES],smoke=[get(F/f'live-smoke-{d}.json') for d in DIES])
        tab['hardware']=hardware(telemetry)
        compress(F/'telemetry.json.gz',telemetry)
    save(F/'summary.json',tab)
    (F/'REPORT.md').write_text(text_report(tab))
    paths=files(blocks)
    (F/'SHA256SUMS').write_text(''.join(checksum(safe(f))+'  '+str(f)+'\n' for f in paths))
    if len(blocks) in (1,18):verify_all()
    print('exported',blocks,'files',check_hashes(F/'SHA256SUMS'),flush=True)
    return paths+[F/'SHA256SUMS']
def verify_all():
    check_hashes(F/'SHA256SUMS')
    verify_dataset()
    published=get(F/'summary.json')
    tab=build(published['blocks'],verify=True)
    if tab['complete']:tab['hardware']=hardware(unpack(F/'telemetry.json.gz'))
    assert [line.split('  ',1)[1] for line in (F/'SHA256SUMS').read_text().splitlines()]==[str(f) for f in files(tab['blocks'])]
    assert json.loads(json.dumps(tab))==published
    assert text_report(tab)==(F/'REPORT.md').read_text()
    print('PASS',len(tab['blocks']),'blocks',tab['first'],'initial',tab['requests'],'requests')
if __name__=='__main__':verify_all()
