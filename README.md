# loop-transformer

## TTC 推理预算分配

仓库保存了在 Ascend 910C 上运行的 P0 至 P0-G 实验，包括代码、题单、生成文本、token ID、硬件计时与只读核验脚本。P0 至 P0-C2 使用 MATH 训练划分，P0-D 至 P0-F 使用 NuminaMath 1.5 训练划分。

- [P2-B4 同流归因、历史答案重排与非整数题](p2b4/PLAN.md) · [B3 交叉复算](runs/p2b4/b3-effects.json) · [校准与确认归档](runs/p2b4/)
- [P2-B3 候选答案选择与保护](p2b3/PLAN.md) · [历史开发回放](runs/p2b3/development.json) · [题单和阶段归档](runs/p2b3/)
- [P2-B2 思考结束后的快照对照](p2b2/PLAN.md) · [学习型策略离线筛选](runs/p2b2/offline.md) · [阶段归档](runs/p2b2/)
- [P2 多次刷新与调优单次、双次对照](p2/PLAN.md) · [P1 事件回放](runs/p2/replay.json) · [题单和阶段归档](runs/p2/)
- [P1 端到端、长窗口与跨模型复核](p1/PLAN.md) · [截止分布与数学等价敏感性](p1/README.md) · [归档](runs/p1/)
- [P0-G Thinking 与官方题集](p0g/PLAN.md) · [运行与复核](p0g/README.md) · [本轮归档](runs/p0g/)
- [P0-F 未知截止与在线刷新](p0f/PLAN.md) · [进度与复核方法](p0f/README.md) · [题单及阶段归档](runs/p0f/)
- [P0-E 多期限与队列补位](runs/p0e/REPORT.md) · [冻结设计](p0e/PLAN.md) · [实测曲线](runs/p0e/deadlines.png) · [逐题结果](runs/p0e/scored.json) · [验证方法](p0e/README.md)
- [P0-D2 独立复核](runs/p0d2/REPORT.md) · [冻结协议](p0d/CLEAN.md) · [实卡结果图](runs/p0d2/replication.png) · [配对统计](runs/p0d2/summary.json) · [多问敏感性](runs/p0d2/multipart.json)
- [P0-D 限时补救](runs/p0d/REPORT.md) · [四种动作与冷热缓存](p0d/PLAN.md) · [核验说明](p0d/README.md) · [联合校验清单](runs/p0d/SHA256SUMS)
- [P0-C2 留出复核](runs/p0c2/REPORT.md) · [预定比较](p0c/CONFIRM.md) · [逐题结果](runs/p0c2/scored.json) · [敏感性分析](runs/p0c2/sensitivity.json)
- [P0-C 截断补救与止损](runs/p0c/REPORT.md) · [预算曲线](runs/p0c/recovery.png) · [三种动作](p0c/PLAN.md) · [候选兜底](p0c/EXTRA.md) · [联合校验清单](runs/p0c/SHA256SUMS)
- [P0-B 完整报告](runs/p0b/REPORT.md) · [对照图](runs/p0b/comparison.png) · [逐题变化](runs/p0b/paired-changes.json)
- [实验设计](followup/PLAN.md) · [分配器规则](followup/METHOD.md) · [等输出 token 回放](followup/TOKEN.md)
- [P0 采样结果](runs/pilot1/pilot_summary.json) · [P0 硬件计时](runs/pilot1/costs.json) · [P0-B 原始分片](runs/p0b)
- [设备与复核说明](followup/README.md) · [校验清单](runs/p0b/SHA256SUMS) · [进度快照](PROGRESS.md)

**P0-F 结果** · [完整报告](runs/p0f/REPORT.md) 在竞赛训练题的触发子集上，周期刷新相对单次初答后续写提升 0.871 个百分点，95% 区间 [+0.381, +1.368]。折算全部竞赛题为 +0.191 个百分点。两个迁移来源的区间均跨零。P0-G 转向启用思考的模型和独立基准题，主要分析全部去重题的限时交付率。

**P0-E 结果** · [P0-E](runs/p0e/REPORT.md) 在 1,536 道新题中有 387 题触发限时补救。64 秒下，24 个续写名额时入队筛重复比 FIFO 少答对 5 题，10 胜 15 负，p = 0.424。全并发续写并预留 3.5 秒收尾在 16、32、64 秒下分别答对 71、85、96 题，直接续写为 25、46、58 题。时间窗口从热缓存开始，单模型单次运行。

在 [P0-D2](runs/p0d2/REPORT.md) 的 768 道新题中，201 题在首轮触顶且没有可解析的整数。热缓存下每批追加 64 秒，直接续写答对 29 道，预留 6 秒回断点收尾答对 45 道，全体从 325 增至 341 题，配对 17 胜 1 负。末尾收尾答对 48 道，与回断点差异不显著。独胜来自补出缺失的终答。首轮和预热单独计时。开发批次 P0-D 存在题面附带答案，单列为探索结果。

P0-C2 留出 326 道新题，冻结整数判分下，先留短候选再续写比直接续写多答对 7 题，201 → 208。放宽答案格式、重新判定触发后为 214 → 219，双侧精确 p = 0.0625。结论受判分器影响，目前没有墙钟提速证据。[查看逐题复判](runs/p0c2/REPORT.md)

P0-B 的 255 道单整数题中，在 546,119 个输出 token 的上限下，均匀分配答对 175 题，学习型分配和简单补答均答对 182 题，后二者逐题判分一致。这是基于实卡生成的离线回放，尚无在线限时加速结论。

### 在 CPU 上复核

在仓库根目录，使用独立 Python 3.11 环境。原机核验使用 NumPy 1.26.4、pyarrow 19.0.1、tokenizers 0.23.3。无需下载模型权重或启动 NPU。

~~~bash
python -m pip install numpy==1.26.4 pyarrow==19.0.1 tokenizers==0.23.3
python -B -m followup.verify
python -B -m p0c.verify --deep
python -B -m p0d.verify
python -B -m p0d.check_clean
python -B -m unittest p0d.test_audit
python -B -m p0e.summary
python -B -m unittest p0e.test_stream p0e.test_audit
~~~

第二条核验命令会重新拟合旧校准集的价值表，复算所有重排，检查 P0-C 与 P0-C2 的题面、原始 token、采样前缀、额度和配对统计。P0-D 与 P0-D2 核验从原始请求重建限时判分，验证缓存、取消、前缀、费用及配对统计。P0-E 额外检查连续补位、重复筛选、首个答案框闭合和短答计费。单测使用模拟流和归档内存副本。默认只读，不会运行引擎。

### 恢复模型

仓库已包含模型配置、分词器、权重索引及 [SHA-256 清单](inputs/model.sha256)。五个原始 BF16 分片共约 16.38 GB，均超过 GitHub 普通 Git 的单文件限制。需要推理时，以下命令从 [Qwen 官方固定版本](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) 取回缺失分片，并核验全部 13 个文件。已有文件若校验不符将原样保留。

~~~bash
python -B restore_weights.py
python -B restore_weights.py --check
~~~

原机环境为 CANN 9.0.0、torch 2.9.0、torch-npu 2.9.0.post2、vLLM 与 vLLM-Ascend 0.18.0、Transformers 5.20.2。归档启动器含原机路径及设备检查，直接运行会读写原机实验目录。复核结果只需使用上方只读命令。临时运行缓存、进程号、锁文件和认证材料不随仓库发布。

### 第三方资料

- [AI-MO/NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8) 标注为 Apache 2.0，详见[来源和筛选复核](p0d/README.md)。

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 的配置及分词器遵循 [Apache 2.0](licenses/Qwen3-8B.txt)。
- [MATH](https://github.com/hendrycks/math) 使用 [EleutherAI 的训练划分](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3)，附 [MIT 许可](licenses/MATH.txt)及[来源和哈希](inputs/math/manifest.json)。

---

## TTC P0 独立预实验（原始记录）

[最新进度快照](PROGRESS.md)。原始 P0 驱动日志在 runs/driver.log，逐 die 日志在 runs/pilot1/die8.log 到 die15.log。八个独立的单 die vLLM 引擎，每个只看见其物理 die。不要向占用中的设备重复提交。

这是依照对话摘要实现的预实验。尚无 Windows 版 PROTOCOL_P0.md 和原始判分器。未执行正式七基线的在线预算比较。所有数据均来自 EleutherAI/hendrycks_math 的 train 分片。只保留带可直接解析的整数标准答案、明确难度、无需 Asymptote 图和题面不超过 650 字符的题目。剔除文本重复，按难度 1–5 等量取样。旧项目只提供本地复制的公开模型和训练数据，未修改。预实验不主张和过去项目的样本独立。

- 模型为 Qwen3-8B BF16，vLLM Ascend 0.18，eager 模式，在本地引擎逐步注入请求，不含 HTTP 开销。
- E1 共 40 题，每个 die 另做一道已知答案的启动测试。主模式关闭 thinking，2048 token。8 道子集另测开启 thinking、8192 token。评测只取最后一个 boxed 内的直接整数，保留所有文本及 token 供复核。格式不符合记为未解析。
- E2 每 die 跑 45 个条件。每次清空前缀缓存。背景并发为 8、16、32、64、128，生成 64 token。在所有背景请求至少生成 8 token 后，注入 0、1、2、4、8 条新序列，锁定生成 32 token。输入由校准题 prompt 拼接裁到 256 token，不包含答案。共享模式复用一个在途请求的 prompt 并提交 n=k，独立模式使用 k 个不同 prompt。两种模式同时改变缓存可用性及分组方式，差异不能单独归因于某一种优化。记录注入时实际进度、首 token、新请求完成时间和原批次完成时间。按同一 die 和背景并发与 k=0 配对，报告有正有负的实测增量。无真实服务 SLO 结论。
- E3 校准和预实验集各 200 题，每题 32 次采样。n=32，关闭 thinking，温度 0.7、top_p 0.8、top_k 20。分批保存原始生成。只能离线估计按采样次数的优化空间。在线预算比较需要独立计时。
- 此批代码与输入摘要见 runs/pilot1.sha256。分片原子落盘。若需重启，先核对哈希、进程与八卡分配，再执行 bash start.sh。监控器独立运行，可通过 python3 -B monitor.py 启动。单进程限时 4 小时，超时保留完成的分片。
