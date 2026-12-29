"""Human-readable report generated exclusively from the verified redacted statistics."""
from p2b4.core import MODELS,ARMS

def interval(pair):return f'[{pair[0]:+.3f}, {pair[1]:+.3f}]'
def pp(v):return f"{v['pp']:+.3f}"
def flag(value):return '通过' if value else '未通过'

def markdown(doc):
    lines=['# P2-B4 · 选择新答案还是恢复历史答案','',
        '[冻结协议](../../p2b4/PLAN.md) · [统计文件](confirm.json) · [B3 交叉复算](b3-effects.json)','',
        f"全体四项主检验{flag(doc['primary_pass'])}。非整数题分层的确认判定{flag(doc['noninteger_pass'])}。"
        '只有主检验全部通过才开启下一组确认判定，其他情形的分层结果仅作探索。','',
        '每个模型在同一批 1,920 道新题上运行三个种子。整数与非整数各半。分词、预填充、取概率和发布均在 128 秒内。'
        '正确交付率按均匀随机截止时的已发布答案积分，未交付计错。'
        '配对区间将同题三个种子绑定，还按每批 24 道题的共同负载重抽。差值单位均为百分点。','']
    for s in MODELS:
        t=doc['models'][s];r=t['results'];p=r['panels'];m=p['all']['metrics'];v=p['all']['effects']
        res=t['resources']['phases']['timed']
        lines+=['## '+('Qwen3-8B' if s=='e2e' else 'DeepSeek-R1-Distill-Llama-8B'),'',
            f"{t['batches']:,} 个批次，{t['die_hours']:.2f} die·h。限时阶段 AI Core 均值 {res['core_mean']:.1f}%，峰值 HBM {res['peak_mib']:,} MiB。",'',
            '### 各自独立计时','',
            '|策略|全体正确交付率|整数|非整数|交付覆盖率积分|128 秒正确数|128 秒交付数|快照数|计费 token|判定均值 ms|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in ARMS:
            h=m[a];d=r['decisions'][a]
            lines.append(f"|{a}|{h['auc']:.3%}|{p['int']['metrics'][a]['auc']:.3%}|{p['frac']['metrics'][a]['auc']:.3%}|{h['coverage']:.3%}|{h['final']:,}|{h['delivered']:,}|{h['shots']:,}|{h['tokens']:,}|{d['mean_ms']:.4f}|")
        lines+=['','joint 是同步计算所有选择规则的测量组，表中列出其 rank 输出。repeat 是完全相同的 grid 独立重跑。'
                '判定时间仅含可解析候选进入策略到决策完成，端到端时钟包括模型侧概率采集。','',
                '### 预定检验','',
                '|范围|比较|差值|按题 98.75% CI|按批 98.75% CI|三个种子|区间判据|',
                '|---|---|---:|---:|---:|---|---|']
        for tag,results in r['gates'].items():
            for key,test in results.items():
                b=p[tag]['effects'][key]
                seeds=' / '.join(f'{x:+.3f}' for x in b['seed_pp'])
                lines.append(f"|{tag}|{key}|{pp(b)}|{interval(b['by_question']['ci9875'])}|{interval(b['by_batch']['ci9875'])}|{seeds}|{flag(test)}|")
        lines+=['','### 同步接收同一份候选','',
                '所有规则等到本次计算全部结束再按同一时刻发布。下表的改善与损害只计算有效数值候选，按相对上一份已发布答案的变化计次。'
                '恢复表示重新发布早先的候选，保持上一份答案不算恢复。','',
                '|发布规则|正确交付率|非整数|相对 grid|按批 95% CI|改善|损害|恢复|恢复带来改善|恢复带来损害|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in ('grid','select','lite','rank','pair','vote','confidence','phase','raw'):
            name='same_'+a
            b=v.get('joint_'+a+'-grid')
            trans=r['transitions'][name]
            delta=pp(b) if b else '0.000'
            lines.append(f"|{a}|{m[name]['auc']:.3%}|{p['frac']['metrics'][name]['auc']:.3%}|{delta}|{interval(b['by_batch']['ci95']) if b else '—'}|"
                        +'|'.join(str(trans.get(k,0)) for k in ['up','down','restored','restored_correct','restored_damage'])+'|')
        lines+=['',f"同流快照的标签上界为 {m['same_oracle']['auc']:.3%}，自然答案照常接管。raw 与上界均为离线回放。",'',
                '### 稳健性与归因','',
                '|比较|差值|按题 95% CI|按批 95% CI|','|---|---:|---:|---:|']
        for key in ['repeat-grid','rank-grid_mean','rank-select','rank-lite','rank-fallback','rank-guard7',
                    'select-grid','select_policy','select_stream','lite-grid','lite_policy','lite_stream',
                    'rank_policy_on_rank','rank_stream_at_grid','joint_rank-pair','joint_rank-lite','joint_rank-confidence',
                    'joint_rank-vote','literal_rank-grid','coverage_rank-grid']:
            b=v[key]
            lines.append(f"|{key}|{pp(b)}|{interval(b['by_question']['ci95'])}|{interval(b['by_batch']['ci95'])}|")
        drift=r['drift']['repeat']
        lines+=['',f"两次 grid 在 {drift['identical']:,}/{t['runs']:,} 道次上的主干 token 完全相同。"
                f"两边都有合格候选的 {drift['matched']:,} 次配对中，{drift['same']:,} 次数值一致。",'',
                'select 和 lite 的 policy 表示两条候选流上规则差的均值，stream 表示两套规则下候选流差的均值。'
                'rank 需要额外概率，只报告在 rank 自己流上的选择增益，与两条流都采用 grid 时的剩余差异。'
                '剩余项可以包含时序、吞吐和生成路径的变化，不能单独解释为任何一种原因。'
                'literal 采用历史规范化判分，coverage 仅看是否有交付。','']
    lines+=['## 跨模型同题比较','','Qwen3 的增益减去 R1 的增益。以下为探索性分析。','',
            '|比较|差值|按批 95% CI|','|---|---:|---:|']
    for k,v in doc['interaction'].items():lines.append(f"|{k}|{pp(v)}|{interval(v['by_batch']['ci95'])}|")
    lines+=['','本轮只覆盖可按单个有理数判分的两个训练来源。不能外推到所有数学表达式或开放式回复。'
            '候选的 token 计费不等同于运行成本或端到端加速。','']
    return '\n'.join(lines)
