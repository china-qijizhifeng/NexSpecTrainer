# r2：融合 cached extension proposal

已完成。相对 r1，64K 单前缀的 event 解码吞吐提高 **1.63%**，三遍无 profiler 完整请求的日志解码估算提高 **0.42%**，含 prefill 的吞吐提高 **0.34%**。proposal GPU span 明显缩短，整请求收益较小。

## 实现与范围

`specforge/hybrid/kernels.py::_cached_extension` 将 anchor/history 写入、缓存读取、MTP 包含判断、survival、候选 token、verify IDs/caps/CSR 和原生 epilogue draft buffer 写入合成一个 Triton kernel。`HybridRuntime` 复用输出 buffer 和 CSR，避免 proposal 图的多 kernel 与输入 staging。

仅在 CUDA、batch 1、已有 lookahead cache、`draft_graph=true`、`mode=extension`、固定预算 15、slot price 0 时启用；其他路径保持现有 graph/eager 调用。

同一 8×H200 allocation，TP8/EP8，并发 1，冻结 65536-token DeNovoSWE 前缀，T=0、seed 42、真实 EOS、最多 256 个输出 token。先运行 r1 reference，再运行 r2；各三遍无 profiler 请求、16 个 event 轮次和 12 个 trace 轮次。模型请求全部使用 nsp，平台生命周期使用 managed prepare/submit/reconcile。

本轮没有执行 shadow differential、跨运行输出相等性或数值无损 gate。

## 实测

| 指标 | r1 reference | r2 fused | 变化 |
| --- | ---: | ---: | ---: |
| 独立 proposal 调用，ms | 0.124499 | 0.017084 | -86.28% |
| 整模型 proposal GPU span，ms | 0.150208 | 0.005888 | -96.08% |
| layout GPU span，ms | 0.006880 | 0.002880 | -58.14% |
| cycle 平均耗时，ms | 12.290112 | 12.093174 | -1.60% |
| cycle 中位数，ms | 11.843488 | 11.627632 | -1.82% |
| event 解码 token/s | 366.148005 | 372.110749 | +1.63% |
| 无 profiler 日志解码估算，token/s | 355.943699 | 357.438649 | +0.42% |
| 含 prefill 的端到端 token/s | 42.268680 | 42.411562 | +0.34% |

独立微基准包含循环提交时的 stream 间隙；整模型 span 为该 serving 步骤的 CUDA event 范围，二者不使用同一个计时分母。不能将 proposal 的 86%/96% 降幅解释为模型整体提速。

两边 event 样本各 16 轮、72 个实际输出 token，AL 均为 4.50，均执行 12 轮六行图和 4 轮十六行图。这里只比较计数和耗时，没有比较输出 token 内容。

| target 行数 | 轮次 / 变体 | r1 cycle 中位数，ms | r2 cycle 中位数，ms |
| ---: | ---: | ---: | ---: |
| 6 | 12 | 11.776176 | 11.613136 |
| 16 | 4 | 13.485440 | 13.345584 |

无 profiler 三遍端到端 token/s：

- r1：42.1681, 42.3989, 42.2397。
- r2：42.2800, 42.4272, 42.5282。

无 profiler 原生日志的平均内部调度间隔由 12.1634 降到 12.0107 ms（−1.25%），但整请求的接受轮数也有变化，因此日志吞吐只提高 0.42%。不以输出长度相同推断输出内容相同。

## 剩余瓶颈与结论边界

融合后的 proposal GPU span 为约 5.9 µs，继续优化这一段的整轮收益空间已很小。verify 占 event cycle 的平均比例仍为 91.95%；target forward 平均 11.0555 ms，整轮平均 12.0932 ms。6/16 行选档和 target forward 的成本仍决定主要性能。

该实验只比较 r1 与 r2 的单个 64K 前缀，服务顺序为 reference → fused，没有 ABBA 重复。不能据此宣称跨上下文、跨数据分布或更高并发的稳定加速，也不能与 r1 的 DSPARK 结果跨 allocation 相乘得到新的 speedup。

## 验收与资源

- 四种 GPU 结构 smoke 通过：长扩展、短匹配、无匹配、不同前缀。
- 当前 11 个 Hybrid Python 文件及 native patch/manifest 共 13 个文件与测量源码快照逐字节相同，见 [源码指纹](../implementation-fingerprints.json)。
- [本地验证](../local-validation.json)：25 项 CPU 测试通过；native 16 文件 patch 的 pristine preflight、apply、idempotency 已通过。
- GPU、controller、observer 及各自副本全部 Succeeded；无活动副本。
- managed UUID：`dfe7b1c3-66e9-4e05-b9b1-8639e593f896`。GPU：`j-1794563718-554647`。
- reconciliation：`2026-11-13T10:13:04.387615+00:00`。
- 回收 441 个文件，440 项逐文件 SHA256 验证通过；archive SHA256：`50199f67af139c696c02c5508255c63a6426b8e021c6c2e59442c2f4ac8710c4`。

源码快照：r1 `9615752d597d1ad43ee94f0189e782351915f3dd`；r2 `04f0e497d120fb677fbed2cea59eafe60d9030ac`。

- [完整分析](analysis.json)
- [微基准回执](artifacts/run/full-model/proposal-benchmark.json)
- [资源最终状态](latest-status.json)
- [回收与指纹收据](transfer-receipt.json)
- [managed manifest](artifacts/run/run.json)

复算：

```bash
python3 acceptance/hybrid-spark-v41-review-20261113/analyze_perf.py \
  acceptance/hybrid-spark-v41-review-20261113/r2/artifacts/run/full-model \
  --output acceptance/hybrid-spark-v41-review-20261113/r2/analysis.json
```
