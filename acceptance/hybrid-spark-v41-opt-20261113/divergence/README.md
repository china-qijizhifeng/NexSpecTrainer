# V4.1 输出分歧定位

本轮将两条 DeNovoSWE 短前缀的分歧定位到 **target forward 已产生不同 logits**。同一 target-only 服务在 T=0 下也不能重复得到相同输出；Hybrid 的完整候选链与 verify shape 相同时，同样出现 logits 排名变化。观测到的 argmax、accept、bonus、commit 和 HTTP 输出均遵循各自的 logits。

这确认了基础 target 执行路径自身存在非确定性，尚未区分具体数值算子与 KV／其他模型状态错误。低精度数值敏感性与证据吻合，但本轮没有定位到首个变化的模型层，不能声称已找到或修复具体 kernel。原来的严格输出一致性 gate 保持失败状态。

## 实验范围

使用原 121 条样本中的 6705／13018-token 前缀，分别对应前两档 8K bin。两者此前在生成位置 13／11 出现过跨运行分歧，且分歧前没有长于六 token 的 commit。每次从原始 token 零开始，最多续写 64 token。

同一 8×H200 allocation 内依次运行 target-only 和**未优化的 Hybrid**；每种模式先交替执行每个前缀八次，随后开启同步探针，各执行四次。四个阶段分别由 `nsp eval` 管理，每阶段另有一次 warmup。下表排除 warmup；总计 48 条测量请求、4 条 warmup。

| 模式 | 每前缀重复次数 | 6705-token 前缀不同输出数 | 13018-token 前缀不同输出数 |
| --- | ---: | ---: | ---: |
| target，未启用 GPU 探针 | 8 | 4 | 6 |
| target，同步探针 | 4 | 3 | 3 |
| 原 Hybrid，未启用 GPU 探针 | 8 | 4 | 6 |
| 原 Hybrid，同步探针 | 4 | 2 | 3 |

每次输入 token 哈希相同，T=0、top_p=1、server seed=42、并发一、radix cache 关闭；所有请求 cached_tokens=0、num_retractions=0。`nsp` 的 request seed 实际为 `42 + index`，并非每次相同；固定版本 [sampler.py](upstream/sampler.py) 的 greedy 分支直接执行 argmax，不使用这些随机数。

诊断源码 `e5ed8f01cb430d354cff28e53b6a195eb83acd42`，原 Hybrid adapter／patch 来自 `0ec794c0a506db753015a5eb2573232c59da463d`。proposal graph、融合 verify、增量 prefill 等优化均未进入这轮服务。权重、镜像和拓扑沿用前次对照。

## 首次分歧的直接证据

在 target-only 的 6705-token 前缀两次带探针请求中，前 13 个输出 token 完全相同。输出索引 13 的竞争项为：

| 竞争 token | 第一次 logit | 第二次 logit |
| --- | ---: | ---: |
| 270：` the` | 28.250 | 28.125 |
| 105659：` pytest` | 28.125 | 28.375 |
| 两项之差：270 − 105659 | +0.125 | −0.250 |

两次 argmax 分别为 270／105659。差异在采样之前已经存在，也不是 `topk` 对相等值的排序差异。本轮一律以实际 argmax 为准；相同 logits 的 tie 均按最小 token ID 处理。

Hybrid 的八对不同输出（四次测量重复内、同前缀两两比较）首次分歧全部满足：**完整十六列候选 IDs、prefix length、verify cap 和 logit 行都一致**，但该行的 target argmax 已不同。首次分歧出现在输出索引 8、13、19。由此，候选选择或 verify 行数变化无法解释这八对差异。候选和 shape 一致并不证明底层 KV 内容相同。

完整 prefill 结束时，重复请求的 logits 已经变化，早于 speculative accept。例如 target-only 四次 6705-token 测量请求首个输出仍都是 25515，但它的 logit 为 33.00／32.75／32.25／32.75。因此本轮问题也存在于纯 target 的 prefill／decode 路径。

首次分歧的 top-2 margin 为 0–0.375，数值变化呈现与 BF16 舍入相符的 0.125／0.25 台阶。固定版本的 logits processor 默认保留输出头原精度，再将 logits 放入 FP32 buffer；转存 FP32 不能恢复此前舍入掉的精度。这支持“较接近的竞争 logits 对数值变化敏感”的解释，无法单独证明变化来自输出头、MoE、attention、TP reduction，还是更早的状态错误。

## 已核对的边界

[probe-analysis.json](r2/probe-analysis.json) 检查八个 TP rank，包含 warmup 和中间 prefill chunk：

- 25,304 行 target logits 的 native argmax 与 PyTorch argmax 全部一致，无非有限值。
- 各 rank 的 argmax、候选 IDs 和最终 accept 决策一致。
- 159 次实际 Hybrid verify、共 1272 次 rank 检查中，correct length、bonus、commit length 均符合捕获 logits 的逐项计算。

[causal-analysis.json](r2/causal-analysis.json) 进一步核对 rank zero 的实际输出：

- 567 次 target decode 的输入 token 与前一次提交的输出一致。
- 159 次 Hybrid anchor 和输出组装全部一致；每个提交 token 都等于相应 target 行的 argmax。
- 18 条带探针请求（含 warmup）的重建输出与 HTTP output_ids 完全一致，末轮按真实输出预算截断。
- 只在此前输出完全相同的首次分歧位置比较 logits，避免将分叉后的不同历史当作同一输入。

这些检查排除了本轮观测到的 accept／输出组装错误；它们不证明 KV 内容正确，也不涵盖所有 64K 或长输出分歧。同步探针改变执行时序，仍不能排除模型算子内部竞争或状态问题。

## 后续定位的顺序

先在同一前缀的分块 prefill 和首次分歧 decode 上对齐各层输入、输出及 KV 校验，找出第一个发生变化的边界，再保存该算子的真实输入做固定输入重放。若固定输入仍产生变化，定位其 reduction／kernel；若输入已变，向前追踪 KV、Engram 或调用状态。

随后可用 FP32 输出头做单变量对照，检查排名翻转是否减少；该对照本身不证明其他层的变化被解决。H200 的 `flashinfer_mxfp4` 实际路由到 FlashInfer CUTLASS W4A16，相关源码固定在 [upstream/manifest.json](upstream/manifest.json)。此版本通用 deterministic 开关拒绝 `dsv4` attention，不能直接作为已验证的修复。

## 回执与复现

Managed Run `a8c4f18c-21d6-4478-825e-ecc38d5ec0dd`；GPU Job `j-1794535911-262564`。四个 nsp Run 与全部输入指纹见 [diagnosis.json](r2/diagnosis.json)。GPU、controller、observer 的 parent 和唯一 replica 均 Succeeded；managed reconciliation 于 `2026-11-13T02:27:47.288203+00:00` 确认 GPU 释放，当前无活动副本。诊断成功表示采集完成，不代表严格输出一致性通过。

回收 848 个文件、19,570,337 bytes；压缩包 3,319,151 bytes，SHA256 为 `dd78dbab9e0e06fab2289fb5391e77ca343b9d72b63b8ce622d2886fe7f6a80b`。归档长度、摘要与 847 项文件内容哈希全部通过，另一个文件为索引自身。平台终态见 [latest-status.json](r2/latest-status.json)。

在仓库根目录可重新计算：

```sh
python3 acceptance/hybrid-spark-v41-opt-20261113/divergence/analyze_probe.py \
  acceptance/hybrid-spark-v41-opt-20261113/divergence/r2/artifacts/run/full-model \
  --output /tmp/hybrid-v41-probe-analysis.json
python3 acceptance/hybrid-spark-v41-opt-20261113/divergence/analyze_causal.py \
  acceptance/hybrid-spark-v41-opt-20261113/divergence/r2/artifacts/run/full-model \
  --output /tmp/hybrid-v41-causal-analysis.json
python3 -m unittest discover \
  -s acceptance/hybrid-spark-v41-opt-20261113/divergence \
  -p test_analyze_causal.py -v
```

三个分析回归覆盖 speculative 输出组装损坏、跨 shape 首次因果分歧以及下个请求的中间 prefill 排除，均通过。临时观测仅存在于独立 Run 的私有 SGLang 副本；交付 runtime 和 patch 没有加入诊断 hook。
