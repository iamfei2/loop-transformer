# P0-B 复核与重放

[冻结实验设计](PLAN.md) · [采样分配规则](METHOD.md) · [追加的等输出 token 回放](TOKEN.md) · [实时进度](../PROGRESS.md)

## 目录

- 实验根目录为 /root/projects/p0_ttc。原始 P0 的 runs/pilot1 与本次 runs/p0b 分开保存。
- runs/p0b 下各 die 目录的 c000 到 c077 是成本条件，h0 到 h3 是每批 8 题、每题 8 条的模型输出。hard.json 与 answers.json 分开供推理与评估读取。
- [硬件成本](../runs/p0b/cost-summary.json)按物理卡留出两颗 die，表中 own 为注入序列中最迟完成的时间，spill 为最慢背景完成时间相对首尾空白均值的变化。单位是毫秒，原始 JSON 为秒。
- [固定采样次数](../runs/p0b/hard-replay.json)和[固定输出 token 上限](../runs/p0b/hard-tokens.json)中，counts 记录按 ids 顺序的采样条数，hits 记录每题判分。校准只用 P0 的 calib。采样顺序打乱 32 次只用于稳定性检查。
- [分析报告](../runs/p0b/REPORT.md)和[对照图](../runs/p0b/comparison.png)读取相同统计文件。清单 SHA256SUMS 的路径以项目根目录为准。

## 只读核验

在本机根目录执行以下命令，仅检查既有数据。需要已经安装的 pyarrow、tokenizers 和本地的原版 tokenizer，不需加载模型权重。

~~~bash
cd /root/projects/p0_ttc
cat /root/projects/BridgeLoop/AGENTS.md
ASCEND_RT_VISIBLE_DEVICES='' NPU_DIES='' PYTHONDONTWRITEBYTECODE=1 /root/ascend-venv/bin/python -B -m followup.verify
~~~

独立核验从各个原始分片重算留出板卡误差、困难集整数判分、采样分配后票数与输出开销。对于截断在 Unicode 字节中间产生的末尾替代符，要求删去残缺尾字符后文本可对齐，且两种文本的判分一致。统计为既成决策的条件结果。未对全局资源竞争下重跑策略的置信区间作估计。

## 运行边界

start.sh 仅用于当前机器的物理 die 8–15。启动前核对当次设备授权、锁、映射、健康和占用，逐进程固定相同的 NPU_DIES 和 ASCEND_RT_VISIBLE_DEVICES。不要在已归档目录直接重跑。若要重复实卡实验，使用独立输出目录并重新冻结清单。finish.sh 是计算阶段入口，会写入报告，核验旧实验请使用上面的只读命令。
