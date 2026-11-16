# V4.1 compact verify 实现与实测

已打通 Hybrid Spark 的六行/十六行 compact target 验证、Engram 和 sparse attention，并完成同一 8×H200 allocation 的完整模型对照。**减少行数确实降低 target forward 成本，但目前没有稳定的端到端收益，严格 token 一致性也未通过。`compact_verify` 继续默认关闭，不能把本轮称为无损加速。**

64K 的 rank-0 CUDA event 中位数：target forward 从 **12.0044 ms 降到 10.5984 ms（−11.71%）**，verify 从 12.0405 降到 11.5435 ms，整轮只从 **13.2892 降到 12.9167 ms（−2.80%）**。整轮均值反而从 13.4917 增到 13.6592 ms，p90 从 14.0912 增到 15.3369 ms。无 profiler 的两轮吞吐没有稳定改善。

主要结果见 [analysis.json](r2/analysis.json)。它分别保留实际验证行数、stream elapsed、CPU 等待、HTTP 吞吐和 token 比较。

实现修复了以下契约：

- Engram 按 ragged 请求边界读取候选与历史；CUDA graph replay 从设备端读取有效行数，不复用 capture 时的 host total。Verify 只读历史，接受后的提交仍由原生 `commit_after_verify` 负责。
- 图重放同时更新请求起点与 CSR 指针。非捕获 batch size 保留捕获网格中的真实 token tier；实际候选数仍有 `batch × 16` 上界，额外容量属于 padding。
- Sparse attention 按相同请求边界映射 packed rows，padding 映射到保留的零 slot；low-ratio 请求和位置元数据在 forward 前统一生成，避免每层按固定 16 行展开。
- Compact 的 host graph admission 只读回一次 cap 向量，并复用该 host 向量生成原生 CPU 元数据。`fused_verify=False`，本轮没有同时改接受算法的数值路径。

原生补丁固定基线为 `38d9e4a3fe4a493b0ae468477a274e83defda81a`，共 16 个文件，SHA256 为 `6bfd00839f743587a822652678882312871669eaed171ed8e4e54b1dd0f5b2c1`。Pristine preflight、apply、重复 apply 和输出 SHA256 均通过，见 [patch-validation-r2.json](patch-validation-r2.json)。

CPU 回归先复现了 Engram 固定宽度断言、图重放起点残留和 sparse `repeat_interleave` 固定宽度错误；修复后通过 31 个真实方法契约场景，覆盖 1/6/16 行、混合 cap、零长度 ghost、非连续 slots、多模态 pad 和 0/64K 位置。GPU 通过 4 个 staging、5 个 admission、14 个 hash/commit、30 次 graph replay、9 个 sparse 请求映射和 3 个元数据 wiring 场景，共 65 项。Wiring 使用真实 constructor，但 expansion/allocator 为 facade；完整模型才是整体 KV 与输出 gate。

证据：[Engram 修复前](cpu-before.json)、[Sparse 修复前](cpu-sparse-before.json)、[最新 CPU 回归](cpu-sparse-after.json)、[GPU 契约](r2/artifacts/run/full-model/gpu-native-contract.json)、[原生差分程序](native_contract.py)、[本机检查](local-validation.json)。本机 13 个单元测试通过、11 个数据环境相关测试跳过；r2 的 runtime 12 项重跑通过。

实验固定官方 Flash-1017 权重、r4 calibrator、TP8/EP8、并发 1、ctx 69632、chunked prefill 4096、radix off、T=0/seed42。DeNovoSWE 原始冻结前缀每 8K bin 按 ID 取第一条，共 9 条；每请求最多生成 256 tokens，允许真实 EOS。各实现先正序/逆序各跑一轮无 profiler 请求，再每 bin 跳过 8 轮并采集 16 轮 events，最后采集 64K 的 12 轮 CPU/CUDA trace。两种实现按 compact→graph 顺序执行，没有随机化 server 顺序。

实际 rank-0 target forward：固定宽度为 **144/144 轮十六行**；compact 为 **131 轮六行、13 轮十六行**，短档占 90.97%。全部使用 CUDA Graph。8 个 rank 均保留 events，整轮中位数跨 rank 的最大跨度为 0.0162 ms。各 bin 的 16 轮都来自同一请求，没有补样跨界。

| 初始 ctx bin | Prefix tokens | 固定 16 行：整轮 / verify ms | Compact：整轮 / verify ms | Compact 六行 / 十六行轮数 | 整轮中位数下降 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–8K | 6705 | 12.4897 / 11.2405 | 12.5408 / 11.1523 | 15 / 1 | −0.41% |
| 8–16K | 12288 | 12.4837 / 11.2327 | 12.5274 / 11.1589 | 16 / 0 | −0.35% |
| 16–24K | 20480 | 12.6532 / 11.4120 | 12.6730 / 11.2976 | 15 / 1 | −0.16% |
| 24–32K | 28672 | 12.7645 / 11.5120 | 12.7240 / 11.3555 | 16 / 0 | +0.32% |
| 32–40K | 36864 | 12.9641 / 11.7154 | 12.7925 / 11.4042 | 15 / 1 | +1.32% |
| 40–48K | 45056 | 13.0362 / 11.7906 | 12.8210 / 11.4394 | 13 / 3 | +1.65% |
| 48–56K | 53248 | 13.1786 / 11.9342 | 12.9469 / 11.5451 | 14 / 2 | +1.76% |
| 56–64K | 61440 | 13.1997 / 11.9558 | 12.8742 / 11.4766 | 16 / 0 | +2.47% |
| 64–72K | 65536 | 13.2892 / 12.0405 | 12.9167 / 11.5435 | 11 / 5 | +2.80% |

Events 测量 current-stream elapsed，包含依赖和 host 提交间隙，不是纯 kernel busy。下面为 64K 中位数，单位 ms；嵌套阶段重叠，各项中位数不能直接相加。

| 阶段 | 固定宽度 stream | Compact stream | 固定宽度 CPU | Compact CPU |
| --- | ---: | ---: | ---: | ---: |
| 整轮 | 13.28917 | 12.91674 | 2.51571 | 11.20591 |
| Draft | 0.90349 | 0.92651 | 0.48130 | 0.74652 |
| Hybrid proposal | 0.14330 | 0.14480 | 0.04415 | 0.04470 |
| Hybrid layout / 选图 | 0.00307 | 0.10098 | 0.00307 | 7.69575 |
| Verify | 12.04053 | 11.54350 | 0.49278 | 1.27660 |
| ↳ Target forward | 12.00440 | 10.59843 | 0.10779 | 0.19502 |
| ↳ Verify preparation | 0.02059 | 0.56138 | 0.30289 | 0.54719 |
| Accept | 0.04163 | 0.03749 | 0.41886 | 0.37479 |
| Hidden → draft KV commit | 0.10651 | 0.10098 | 0.61486 | 0.58374 |

Compact 的 cap D2H 让 CPU 等待此前排队的 GPU 工作，7.70 ms 不能直接解释为新增 GPU 延迟，也不能当作消除后必得的收益。对应 layout stream elapsed 只增加约 0.098 ms。Verify preparation 从 0.0206 增到 0.5614 ms；逐轮 `verify − verify_forward` 的中位数从 0.0061 增到 0.3551 ms，后者包含 pack、CPU metadata bookkeeping 和图外 logits/hidden scatter，不能全部记为 scatter kernel 的计算时间。

64K 按实际宽度拆分：compact 六行的 11 轮整轮中位数为 12.8751 ms、target forward 为 10.5585 ms；十六行的 5 轮分别为 15.3369 和 12.9991 ms。长档走 ragged 路径的成本高于固定 16 行路径。分组样本数小且专家路由不同，不能作为固定输入的纯因果对照，但说明只看混合 p50 会漏掉长档代价。

两份 kernel trace 各保留中间 9 轮，launch-to-stage 关联率均约 99.71%。固定宽度均为十六行；compact 保留轮中 4 轮六行、5 轮十六行。Target 内 MoE W4A16 GEMM 累计约 2.533→2.428 ms/轮，mHC 约 1.750→1.690，indexer 约 1.088→0.856；类别可跨 stream 重叠，不能相加成关键路径。Compact trace 的长档比例高，不能把这组均值解释为六行 kernel 的净收益。

Trace 中 cap D2H 使同一个 `HS/cycle` 在两个 CUDA stream 上各有 GPU annotation。分析器已按 CPU External id 合并，避免把 12 轮误算为 24 轮；相关回归先失败、修复后四项分析测试通过。按同一 9 个逻辑轮计算，GPU annotation wall 中位数为 14.010/17.823 ms，无 kernel 执行区间为 0.817/4.650 ms。Trace 对同步/图提交的扰动明显，不能用它替代 events 或无 profiler 吞吐。

无 profiler 的 HTTP 端到端结果（包含 prefill，排除 warmup）：

| 实现 / 请求顺序 | 输出 tokens | Verify cycles | AL | tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 固定 16 行 / 正序 | 2218 | 563 | 3.9396 | 71.8187 |
| Compact / 正序 | 2166 | 539 | 4.0186 | 70.5839 |
| 固定 16 行 / 逆序 | 2166 | 529 | 4.0945 | 71.0288 |
| Compact / 逆序 | 2219 | 551 | 4.0272 | 71.9961 |

正序 compact 吞吐低约 1.72%，逆序高约 1.36%；输出长度、轨迹与路由均不同，不能合成一个可信的速度提升比例。64K 单请求固定宽度两轮耗时 6.1602/6.1979 秒，compact 为 6.1515/6.1706 秒，差别也不足以证明稳定收益。

**一致性 gate 未通过。** 两轮 graph-vs-compact 均仅 1/9 完全相同；固定宽度自身重复为 6/9，compact 自身重复为 3/9。最早跨实现差异在输出 index 11，64K 在 index 142；不能因为旧路径也不重复，就把新增差异归为已有噪声。当前数据尚未区分改变行数后的数值路径差异与 KV/metadata 错误，需固定候选、prefix 和 KV 的 forward replay 才能作因果判断。严格比较见 [graph-vs-compact.json](r2/artifacts/run/full-model/graph-vs-compact.json)，逐样本重复性见 [analysis.json](r2/analysis.json)。

下一步性能实现应优先减少 compact 的 pack/metadata/scatter host 提交，并研究长档复用原来的 full-block 快路径；不应先扩大 mHC 数值融合范围。对应验收仍需固定输入/KV 的 forward 对照、完整模型 token gate，以及含长档比例和尾延迟的整轮测量。当前补丁保留为显式实验开关，不能用于默认 serving。

本轮只覆盖每 8K bin 一个冻结前缀、并发 1，不代表 SWE 成功率、完整数据分布或多请求 serving。局部模块检查覆盖异构 batch layout，完整模型没有并发 batch 验收。两轮请求顺序相反，但 server 顺序未随机化。

复算：

```bash
python3 acceptance/hybrid-spark-v41-compact-20261113/analyze_compact.py \
  acceptance/hybrid-spark-v41-compact-20261113/r2/artifacts/run/full-model \
  --output acceptance/hybrid-spark-v41-compact-20261113/r2/analysis.json
python3 -m unittest discover \
  -s acceptance/hybrid-spark-v41-opt-20261113/profile \
  -p test_analyze_profile.py -v
```

r1 的 GPU 局部契约已通过，固定宽度模型完成，但 compact 在 sparse attention 的固定宽度 `repeat_interleave` 处捕获失败；由 r2 修复。r1 是部分结果，不与 r2 拼成性能比较。原始身份和产物均保留在 [r1](r1/preparation.json)。

r2 源码快照为 `59d2404d4e7e8190d7b1c8a9f4d67fdcd2c82983`，镜像 digest 为 `03a08910ead2720094402c9bc36fa896611a60e48b6ffb026f0ca6be3a9fd298`；GPU 节点为 `lg-cmc-gpu-0391.host.lg.shzhisuan.com`。Managed UUID 为 `e58649f7-6e5e-40b1-84bc-80aa22989507`，GPU `j-1794553404-793416` 因严格输出 gate 以 Failed 终止，26 个 `nsp eval` 均 succeeded。Controller `j-1794553356-303692`、observer `j-1794553356-911153` 及副本均 Succeeded。GPU 于 `2026-11-13T07:21:52.285551+00:00` 完成终态 reconciliation，三项作业和副本均无活动资源。

全部 GPU 生命周期经 `training_run.py prepare/submit/reconcile`，实际模型请求全部使用 `nsp eval`。1035 个文件已回收，索引内 1034 个逐项 SHA256 已核对；归档 21,798,545 bytes，SHA256 `51643dabd0ca20d19046dbcc5ac17c8fed597b734506406b1173bdd045369607`。回执见 [preparation](r2/preparation.json)、[managed run](r2/artifacts/run/run.json)、[终态](r2/latest-status.json)、[传输校验](r2/transfer-receipt.json)。
