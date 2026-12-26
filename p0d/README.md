# P0-D 复核与运行说明

[冻结设计](PLAN.md) · [数据清单](../runs/p0d/manifest.json) · [结果](../runs/p0d/REPORT.md) · [校验表](../runs/p0d/SHA256SUMS)

第一批题面存在附带答案的情况。主结论请先看 [P0-D2 新题复核](../runs/p0d2/REPORT.md)与[其冻结条件](CLEAN.md)。两批保留各自的原始题面、模型输出和运行顺序。SHA-256 清单覆盖两批。

## 只读核验

从项目根目录使用 Python 3.11，NumPy 1.26.4、tokenizers 0.23.3、pyarrow 19.0.1。以下步骤不依赖模型权重、网络或 NPU。

~~~bash
python -B -m p0d.verify
python -B -m p0d.check_clean
python -B -m unittest -v p0d.test_audit
python -B -m p0d.status
python -B -m p0d.status --clean
~~~

核验覆盖题库去重、逐题原始 token 和文字、动作前缀、缓存计数范围、种子、采样预算、流式时间戳与终止状态。独立解析最后一个答案框，按 64 秒发布记录重建选择，再与汇总和配对检验交叉核对。负例测试仅修改内存副本。当前状态命令只读状态文件和已采集的遥测。运行时可用 verify 的 --partial 参数审计已完成的分片。可选画图模块使用 matplotlib 3.11.2。

## 原始训练划分来源

[AI-MO/NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8) 标注为 Apache License 2.0，许可正文见仓库中的 [Apache 2.0 副本](../licenses/Qwen3-8B.txt)。两批各保存 768 道英文题面和整数标签。重排后的题目保留来源、题型及原始行号，省去参考解。来源为 0、2 号训练分片，分片 1 不参与筛选。没有启用官方测试集。标签取自数据集，过滤和人工抽查都不能替代数学证明。

如需独立复现筛选过程，安装 requests 后运行下面两步。第一步下载固定版本的三个原始 train 分片到项目内 .runtime/p0d_data 并核验源端 SHA-256，第二步从原始数据重新生成集合并与归档逐字段比较。已有归档不改写。

~~~bash
python -B -m p0d.source
python -B -m p0d.prepare
python -B -m p0d.clean
~~~

## 实卡代码边界

start.sh、start2.sh 和 preflight.sh 面向原机，要求恢复固定版本 Qwen3-8B 权重与原机软件环境。实卡脚本不用于只读复核。预检查在 8 号 die 验证已知答案、缓存清空与命中、真实中断和重用。正式启动器先检验冻结表、设备可见性、空闲、健康及锁，使用 8–15 号 die 各一个引擎。已完成分片跳过。需要独立重跑时请在单独实验目录中准备新的输出路径，不要直接修改本次归档。

每个分片的 initial.json 保存首轮输出。hot 或 cold 开头的八个文件包含每个条件的请求、生成 token、完成原因以及调度时间。parts 中的 begin 是本组请求提交结束的时间，steps 是每批流式迭代返回的相对时间。首 token 延迟从该请求提交开始计算。cancel_start 与 end 之间包含取消和设备同步。每个分支解析完成时记录可用时间。最迟 64 秒解析出的答案才计入决策。任一短候选均计入 22 个提示词 token。已取消请求的 token 计入消耗，即使答案未交付。未计入模型内部未对外返回的计算。

模型对同一前缀的不同调用可能因为长度、并发和数值误差产生不同样本。表中的共同前缀一致仅指一对输出在较短者长度内 token 全等。缓存命中率以命中的输入 token 数除以该组全部输入 token 数。热缓存重放预热、首轮和补救阶段分别计时，不可把预热成本当作线上免费。
