# TTC · P0-B 补充验证

更新时间 2026-12-26 09:03:07 UTC

|物理 die|阶段|并发条件|难题|
|---|---|---|---|
|8|COMPLETE|78/78|32/32|
|9|COMPLETE|78/78|32/32|
|10|COMPLETE|78/78|32/32|
|11|COMPLETE|78/78|32/32|
|12|COMPLETE|78/78|32/32|
|13|COMPLETE|78/78|32/32|
|14|COMPLETE|78/78|32/32|
|15|COMPLETE|78/78|32/32|

并发条件 624/624，困难题 256/256，已保存生成 2048/2048。
运行中 0 个，已完成 8 个。每六个条件或八道题落盘一次。

Qwen3-8B · MATH 训练集 · 64 道 L4、192 道 L5 · 无官方测试题。
本轮测量固定长度下的耗时，分配策略按采样次数离线回放。尚未进行在线截止时间对比。

[实验方案](followup/PLAN.md) · [工作日志](runs/p0b/driver.log) · [上一轮进度](runs/p0b/previous-progress.md)

采集完成。核验与分析见 runs/p0b。

**全部核验通过。** [分析报告](runs/p0b/REPORT.md) · [对照图](runs/p0b/comparison.png) · [校验清单](runs/p0b/SHA256SUMS)
