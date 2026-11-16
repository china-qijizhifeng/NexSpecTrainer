# AV 融合算子验收

393 项 H200 检查通过，含 float32 survival 的阈值边界、NaN/Inf、非连续输入、host/device 预算、cap/CSR 与动态图重放。

| 调用间隔 | 原实现 µs | 融合 µs |
| --- | ---: | ---: |
| 单链 cap 统计 | 38.79 | 12.15 |
| cap 截断 + CSR | 22.10 | 14.72 |

7 次重复，每次 300 次顺序调用，报告 CUDA events 测得调用间隔中位数。
该间隔包含主机提交导致的 GPU 空档，不能解释为纯 kernel 执行时间，也不代表整模型增益。
整模型吞吐单列于 tier-fused-perf-r1。GPU 与 CPU 控制作业和全部副本已终态。
