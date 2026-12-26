# P0-E · 复核说明

[冻结设计](PLAN.md) · [正式结果](../runs/p0e/REPORT.md) · [联合校验表](../runs/p0e/SHA256SUMS)

## 时间线与数据

1. 53ddf9a 冻结 1,536 个新题、推理规则、期限、调度对照和比较方向。数据来自 [NuminaMath-1.5 固定版本](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8) 的训练分片 0、2。题目与标签分文件保存。题单已重排，保留从零开始的分片号和行号，省略参考解。数据集标注 Apache 2.0，许可正文见[副本](../licenses/Qwen3-8B.txt)。只使用原机已有的权重和本项目内的训练分片。
2. 7b94344 提交调度器实现与独立核验，eb997ef 固定首轮所有输出及首次冒烟代码。第一轮队列冒烟的输入长度为 127，小于 128 token 的 KV 缓存块，缓存检查触发中止。没有提交限时实验请求。81762b5 将合成冒烟前缀改为 289 token 并分别记录断言。沿用同一批首轮，所有设备在正式计时前重做缓存、首框停止、取消及连续补位测试。
3. 第一次冒烟的日志和旧版代码清单保留在 cache-smoke-127 子目录。要检查其中的旧版 worker，请从 eb997ef 读取 Git 对象。其余原始文件均未重采。公开日志遮去分布式通信主机地址。可选 Triton 内核的导入诊断不影响 Ascend eager 后端。敏感性检查仅用于解释结果，未参与策略选择。

## CPU 只读核验

与根目录相同的 Python 3.11 环境，使用 numpy、pyarrow、tokenizers。核验不需要下载模型、访问设备或联网。请勿以 -O 禁用断言。命令从项目根目录运行。

~~~bash
sha256sum --quiet -c runs/p0e/SHA256SUMS
python -B -m p0e.check_initial
python -B -m p0e.replay
python -B -m p0e.summary
python -B -m unittest p0e.test_stream p0e.test_audit
~~~

summary 会先执行 verify。它检查每题初始提示、采样种子、真实队列的准入顺序、每步在途数、重复命中位置、首框停止、交付时刻、追加计费和判分，再从原始分片重建配对表与资源统计。模拟流单测与归档破坏测试只操作内存副本。只查已完成分片可用 python -B -m p0e.verify --partial，读取进度可用 python -B -m p0e.status。可选绘图模块 p0e.plot 使用 matplotlib，运行会重新生成图片。

原始训练分片不入 Git。要复现筛选，可按 [P0-D 说明](../p0d/README.md) 准备原始 train 文件，再运行 python -B -m p0e.prepare，与归档逐字段比较。标签出自数据集，未逐题人工验算。P0-D2 的回放表使用旧分片记录的首末步，检查连续 token 数等于步数后，以相对秒数截断和重判。它没有模拟新的调度时钟或释放名额。

## 原机运行与计量

原机入口分别为 bash p0e/start.sh initial 与 bash p0e/start.sh queue。运行脚本依赖冻结摘要、固定的 Ascend 软件环境与本地目录。正式运行时，在两阶段之间将每个已完成的 READY 状态保留为 initial-ready.json，并生成 queue.sha256 绑定新产生的首轮输出。当前归档已完成，请在独立的实验目录重建输入及派生清单后再独立采样，不要在归档上重启。正常恢复会跳过已完成的批次，保留未完成组的日志。启动前需要核验旧分片及 8–15 号 die 的空闲、映射和健康状态。

每个 die 子目录含首轮的两个 initial 文件、冒烟以及各策略的 JSON。自然续写与收尾的 enter、exit 为该段已完成的引擎迭代数。busy 记录每步在途请求数。tokens 和 text 保存所有输出，sha 为实际输入 token 数组的 SHA-256。自然续写读到的历史为题面加首轮，收尾读到的历史还包含已获续写以及固定指令。natural_at 为整批自然结果解析完成时间，seconds 为最终交付时间。各分支独立检查期限，过期短答不得分。追加费用计入取消请求的返回 token 和短答指令，不包含已存在的前缀、缓存重放及引擎内部未返回的计算。

queue_flows 的 matched_min 与 matched_max 来自同一步的强制中止数、自然离开数和实际新增数，分别为先把补位归给自然离开者、先归给强制中止者得到的界限。它们描述队列流动，无法确认某一道题因另一题被提前截停而答对。summary 中 transfer_vs_fifo 的两位键表示该策略、FIFO 是否分别获得自然续写机会。short 仅运行一次，按各个期限判定同一发布，禁止三次累计计费。
