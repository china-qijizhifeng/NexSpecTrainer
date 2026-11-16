# r1：扩展优先、提前扫描与 6/16 行验证

状态：GPU、controller、observer 及各副本均 Succeeded；2113 项逐文件 SHA256 核对通过。源码 `9615752d597d1ad43ee94f0189e782351915f3dd`。

同一 8×H200 allocation，TP8/EP8，并发 1。九个冻结的 DeNovoSWE 前缀，每个 8K 档一个，最长 65536 token。T=0、seed 42、真实 EOS、最多 256 个输出 token。服务顺序为 DSPARK → lookahead → lookahead → DSPARK；每个服务三遍无 profiler 请求，每档另外采集 16 个 CUDA event 轮次。模型请求均经 nsp。

本轮按用户要求只研究性能，没有执行 shadow differential 或输出 token 相等性 gate。

## 汇总

| 指标 | DSPARK | r1 lookahead |
| --- | ---: | ---: |
| event 轮次 | 288 | 288 |
| event 实际输出 / 轮（AL） | 4.0278 | 4.2222 |
| event 平均每轮时间，ms | 11.2935 | 11.8374 |
| event 解码 token/s | 356.647 | 356.684 |
| 实际平均 target 行数 | 6.0000 | 7.4236 |
| 无 profiler 内部日志轮次 | 3242 | 3128 |
| 无 profiler 日志解码估算，token/s | 346.167 | 347.371 |
| 含 prefill 的端到端 token/s | 73.350 | 72.359 |

247/288 个 event 轮次使用六行图，41/288 个使用十六行图，全部命中 CUDA Graph。相对固定十六行，平均 target 行数减少 53.6%。AL 提高约 4.8%，平均每轮耗时也增加约 4.8%，收益相抵。完整无 profiler 日志给出 +0.35% 的解码估算，不能据此声称稳定加速；含 prefill 的汇总吞吐下降 1.35%。

## 按 8K 档观察

这里的档位来自冻结前缀。最多 256 个新增 token 不会越过这些样本所在的 8K 边界。每档只有一个前缀，代表该位置的测量，不能推广为该长度区间的平均性能。

| 起始上下文 | event token/s：DSPARK → r1 | event 比值 | 完整无 profiler 日志估算比值 |
| ---: | ---: | ---: | ---: |
| 6705 | 492.06 → 445.44 | 0.9053× | 0.9942× |
| 12288 | 282.06 → 307.47 | 1.0901× | 0.8832× |
| 20480 | 384.07 → 383.08 | 0.9974× | 0.8875× |
| 28672 | 272.19 → 374.40 | 1.3755× | 1.2279× |
| 36864 | 264.32 → 320.00 | 1.2106× | 1.0574× |
| 45056 | 461.14 → 391.37 | 0.8487× | 0.9198× |
| 53248 | 333.79 → 331.91 | 0.9944× | 1.0457× |
| 61440 | 285.41 → 286.94 | 1.0054× | 0.9937× |
| 65536 | 435.23 → 367.71 | 0.8449× | 1.0540× |

event 的 64K 窗口为每服务 warmup 后的十六轮，AL 为 DSPARK 5.00、r1 4.50；完整请求会走到其他输出位置，两者的接受长度变化不同，所以这两种口径不能互换。

## 剩余开销

- 64K 六行轮的 cycle 中位数约 11.75 ms，十六行轮约 13.48 ms。前者仍比 DSPARK 的 11.48–11.51 ms 慢约 0.25 ms。
- r1 cached proposal 仍为约 0.150–0.152 ms；verify preparation 为约 0.049 ms，DSPARK 为约 0.020 ms。r2 以单个 kernel 取代 proposal 中的多个 kernel、输入 staging 和 layout 重建。
- CPU layout 等待约 7.8 ms 会与已有 GPU 工作重叠，不能直接当成新增 GPU 空转时间；CUDA event cycle 也不能与 CPU 各段相加。
- torch profiler 采集会扰动这条带 host 同步的路径：64K lookahead trace 的 cycle 中位数 14.53 ms，高于 event 的约 11.81 ms。trace 用于辨认 kernel 和依赖，不用于宣称吞吐。

## 可追溯产物

- [完整分析](analysis.json)
- [资源终态](latest-status.json)
- [SHA256 回收收据](transfer-receipt.json)
- [managed run manifest](artifacts/run/run.json)
- [输入与实验顺序](artifacts/run/full-model/inputs.json)

日志估算读取三遍无 profiler 请求的每轮原生日志，以 nsp Run 创建时间、输入 token 数和 native verify 计数逐项核对请求顺序；排除每请求首尾日志，再由日志的 accepted length / token/s 还原调度间隔。日志数值经过舍入，该估算独立于 event 计时；不把日志 cap 当成真实 target 行数。
