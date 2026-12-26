"""Rebuild the reader report and the PNG from local summary tables."""
from followup.design import *
from followup.allocate import METHODS
from followup.replay import compare
from statistics import mean

NAMES=dict(uniform='均匀',random='随机',margin='票差',repair='优先补答',length_margin='票差与长度',
           retry_stop='补答成功即停',calibrated='校准收益',calibrated_token='校准收益 / 预计 token')
def table(a,z):
    rows=['|方法|等次数答对|输出 token|等 token 上限答对|实际采样次数|等 token 上限下 32 次重排均值|',
        '|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        v=a['metrics'][m];u=z['metrics'][m]
        rows.append(f"|{NAMES[m]}|{v['correct']}|{v['tokens']:,}|{u['correct']}|{u['generated']}|{z['perm_mean'][m]:.2f}|")
    return '\n'.join(rows)
def pair(v):
    return (f"{v['w']} 胜、{v['l']} 负、{v['t']} 平，差 {v['net_pp']:+.2f} 个百分点，"
            f"配对区间 [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]，双侧精确 p = {v['exact_p']:.4g}")
def generate():
    costs=load(ROOT/'cost-summary.json')
    extra=load(ROOT/'secondary.json')
    info=extra['resources']
    d=costs['decision']
    doc=['# TTC P0-B 实卡补测与离线分配回放','',
         f"物理 die 8–15，8 个独立的 Qwen3-8B BF16 引擎。采集用时约 {info['wall_s']/60:.1f} 分钟，"
         f"工作进程共 {info['die_hours']:.2f} die·小时，单 die 峰值分配 {info['peak_allocated_gib']:.2f} GiB。"
         f"每个进程从首次加载到写完最后一批计时。原始生成 {info['hard_tokens']:,} 个输出 token，"
         f"2,048 条中有 {info['hard_truncated']} 条达到上限。新题中 {info['hard_prompt_lt128']}/256 道提示短于 128 token。",
         '', '## 成本预测','',
         f"主检验按整块物理卡留出。短提示下，联合表相对较强的单变量表，外溢 MAE 的变化为 {-d['mae_reduction_pct']:+.2f}%，"
         f"在 {d['wins']}/4 块卡上改善。预设门槛为下降至少 10% 且 3/4 块改善。结论为{'通过' if d['passes'] else '未通过'}。",'',
         '|模型|短提示外溢 MAE (ms)|新增请求耗时 MAE (ms)|外溢排序正确率|旧长提示表外推到短提示的外溢 MAE (ms)|',
         '|---|---:|---:|---:|---:|']
    for m,name in zip(['constant','action','load','additive','joint'],['全局中位数','仅新增数 k','仅背景并发 b','两个边际中位数相加再减总中位数','b 与 k 联合表']):
        x=costs['short_leave_board']
        doc.append(f"|{name}|{x['spill'][m]['mae_ms']:.2f}|{x['own'][m]['mae_ms']:.2f}|{x['spill'][m]['rank']:.1%}|{costs['old_to_short']['spill'][m]['mae_ms']:.2f}|")
    sh=costs['short']
    doc.extend(['',f"短提示零注入两次测量之差的绝对值中位数为 {costs['median_abs_control_drift_ms']:.1f} ms。"
                f"{sum(x['negative'] for x in sh.values())}/320 组实测增量为负，保留原值。排序按同背景下不同注入数量逐对比较，平票记 0.5。"
                "旧长提示外推还受到计时轮次、对照次数及系统状态变化影响，不能把差异全归给长度。", '',
                '256 token 输入的 24 组四路对照中，冷启动的四个独立请求均记录到组内复用。每次合并提交 n=4 只暴露父请求计数，不能据此推断四个子请求均未命中。',
                '','|比较|首条 token 中位差 (ms)|新增请求完成中位差 (ms)|背景最迟完成中位差 (ms)|',
                '|---|---:|---:|---:|'])
    for key,name in [('warm_minus_cold_group0','热减冷，分开提交'),('warm_minus_cold_group1','热减冷，合并提交'),
                    ('group_minus_single_warm0','合并减分开，冷'),('group_minus_single_warm1','合并减分开，热')]:
        doc.append('|'+name+'|'+''.join(f"{costs['cache_effect'][f+'_'+key]['median_ms']:+.2f}|" for f in ('ttft','own','spill')))
    doc+=['','## 预算分配','',
          '题目来自 MATH 训练集。这批实卡输出只用于离线前缀回放，未执行在线调度器限时对比。主评估取 255 道单整数题。另保留一道双答案题及截断判分的敏感性检查。'
          '所有策略先全覆盖。等次数比较中，补答成功即停允许结余。等输出 token 上限为事后追加的探索性检查，按均匀分配的实际开销中止，扣除未完成输出的 token。重排只改变题内顺序。']
    for name,label in [('hard','新困难集'),('pilot','旧开发集')]:
        a=load(ROOT/f'{name}-replay.json')
        z=load(ROOT/f'{name}-tokens.json')
        n=extra[name]['n']
        doc+=['',f"### {label}（{n} 题）",'',
              f"首条采样答对 {extra[name]['first_pass']}，首条未解析 {extra[name]['first_missing']}，全部采样中至少命中过一次的题目有 {extra[name]['any_correct']} 道。"]
        for k in ['2','4']:
            x=a[k];y=z[k]
            doc+=['',f"#### 每题平均 {k} 次，或总上限 {y['cap']:,} 个输出 token",'',
                  table(x,y),'',f"已知答案并允许按前缀停止的最优答对数，等次数上限为 {x['oracle']}，等 token 上限为 {extra[name][k]['token_oracle']}。"
                  "这是事后上限，无法直接部署。",'',
                  '等次数下，校准收益相对均匀为 '+pair(x['calibrated_vs']['uniform'])+'。',
                  '等 token 上限下，校准收益相对均匀为 '+pair(y['metrics']['calibrated']['vs_uniform'])+'。']
            if name=='hard':
                best=max(('uniform','random','margin','repair','retry_stop','length_margin'),key=lambda m:y['metrics'][m]['correct'])
                v=compare(y['metrics']['calibrated']['hits'],y['metrics'][best]['hits'])
                doc+=['',f"等 token 上限下，校准收益相对本次得分最高的简单方法（{NAMES[best]}）为 "+pair(v)+'。该对照为事后选择。']
    doc+=['','## 判分与解释边界','']
    for case,desc in [('dual','将需要同时回答 5 和 −3 的 precalculus/62 纳入，按双答案核对'),('strict','剔除双答案题并对所有截断回答弃权')]:
        a=load(ROOT/(case+'-replay.json'))['2']
        doc.append(f"{desc}。平均 2 次下，均匀 {a['metrics']['uniform']['correct']}/{a['questions']}，校准收益 {a['metrics']['calibrated']['correct']}/{a['questions']}。")
        doc.append('')
    doc+=['主比较为难题等次数 2 次下校准收益对均匀。区间是对已经作出的逐题决策做 10,000 次配对 Bootstrap，'
          '未纳入全局预算重新分配或重新训练的不确定性，其余比较均为探索性，未做多重检验校正。'
          '所有数据来自训练划分，未考察官方测试集。','',
          '[成本原始汇总](cost-summary.json) · [困难集逐题记录](hard-replay.json) · [等 token 记录](hard-tokens.json) · [资源与敏感性](secondary.json) · [核验代码](../../followup/verify.py)']
    doc[2:2]=["**本轮决策**　暂停细化背景延迟交互表，优先验证截断后如何分配剩余时间。低预算下，校准分配未超出简单补答。",'',
        "在 546,119 个输出 token 上限下，均匀分配答对 175/255，校准分配和补答成功即停均答对 182/255，后二者逐题对错相同。相同采样次数下，校准分配使用的输出 token 比均匀分配多 31.5%。",
        "等 token 的 7 道新增正确题都来自 Level 5。6 道原先两次都截断，另 1 道返回了错误的非整数答案。均匀分配能解析出整数却答错的 41 题中，没有一题被校准分配救回。两票不一致取较早一票，这限制了均匀两次投票对已有答案的修正作用。不能从这个对照推出对所有推理任务都适用的结论。",'',
        "[逐题变化与原始文本](paired-changes.json) · [核验日志](verify.log) · [复核说明](../../followup/README.md)",'',
        "![硬件耗时误差与两种预算的逐题净收益](comparison.png)",'']
    (ROOT/'REPORT.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__':generate()
