# Candidate 8 verifier ablation

固定 8 行 target verify 在本轮 64K DeNovoSWE pilot 中，cycle p50 从 **13.281 ms 降到 12.109 ms（−8.83%）**，p90 从 **14.103 ms 降到 12.198 ms（−13.50%）**。9 个 8K bin 的两轮无 profiler 吞吐为 **72.169 / 72.083 tok/s**，fixed16 为 **70.398 / 70.474 tok/s**，观测增加 **2.52% / 2.28%**。

输出一致性 gate 未通过：fixed16 对 candidate8 两轮均只有 **2/9** 请求 token 完全相同，64K 首次分歧均在 output index 142。因此这里的性能是实测观察，尚不能称为无损加速，也不能把跨输出轨迹的速度差全部归因于宽度。

本实验沿用原生 `speculative_num_draft_tokens` 语义：**8 行 = 1 个 anchor + 最多 7 个 draft candidate**。MTP 头仍一次提出 5 个候选；GPU n-gram 仍搜索 15 个候选并使用相同校准器。先按原算法选出完整链，再截取前 7 个候选。没有开启 fused acceptance、IO fusion，也没有修改生产默认值。用户若指的是 8 个 draft candidates，则应对应 9 行；这轮未运行 9 行。

同一个 8×H200 allocation，顺序 fixed16 → candidate8 → compact6/16，TP8/EP8、concurrency=1、T=0/seed42、ctx=69632、prefill chunk4096、radix off、每次真实 EOS、最多生成 256 tokens。数据为既有冻结 DeNovoSWE prefixes，每个 8K bin 按 ID 取首条，共 9 条；先测 64K，再测其他 bin，无 profiler 两轮采用正序与反序。每 bin 保存各 rank 的 16 个 event cycle，64K 另存 12 轮 CPU/CUDA trace。每配置 14 个 `nsp eval`，总计 42 个，全部 succeeded。

64K rank0 CUDA events（各 16 cycles；包含 GPU 等待与提交空隙；阶段相互嵌套）：

| 阶段，ms | fixed16 p50 | fixed8 p50 | compact6/16 p50 |
|---|---:|---:|---:|
| cycle | 13.28118 | 12.10888 | 13.12930 |
| draft | 0.90179 | 0.90536 | 0.90774 |
| hybrid_proposal | 0.14318 | 0.14546 | 0.14565 |
| hybrid_layout | 0.00288 | 0.00290 | 0.12597 |
| verify_prepare | 0.02018 | 0.01970 | 0.68541 |
| target_forward | 11.98821 | 10.83634 | 10.57670 |
| verify | 12.02246 | 10.87024 | 11.71101 |
| accept | 0.03966 | 0.03923 | 0.03907 |
| hidden_commit | 0.10424 | 0.10208 | 0.10542 |

fixed8 的 target forward p50 降 **9.61%**。它直接用固定 8 行图，prepare 约 0.0197 ms、layout 约 0.0029 ms；compact 虽然 target forward 更短（16 个观测 cycle 中 11 次 6 行、5 次 16 行），prepare 约 0.6854 ms、layout 约 0.1260 ms，加上 pack/图外恢复与 CPU 提交，cycle p50 仍为 13.129 ms，p90 达 15.539 ms。fixed8 的逻辑 cap 仍在 6/8 间变化，但 target 始终计算固定 8 行，避免了 CPU 选择6/16图的 D2H。

全部 9 bins 的实际 target 图尺寸：fixed16 **144/144 次 16 行**；fixed8 **144/144 次 8 行**；compact **129 次 6 行、15 次16 行**，全部使用 CUDA Graph。

| Prefix 所在 8K bin | fixed16 cycle p50，ms | fixed8 cycle p50，ms | fixed8 变化 |
|---|---:|---:|---:|
| 0–8K | 12.4017 | 11.5967 | -6.49% |
| 8–16K | 12.4545 | 11.6665 | -6.33% |
| 16–24K | 12.6325 | 11.8027 | -6.57% |
| 24–32K | 12.7563 | 11.8526 | -7.08% |
| 32–40K | 12.9447 | 11.9938 | -7.35% |
| 40–48K | 13.0403 | 12.0052 | -7.94% |
| 48–56K | 13.1456 | 12.0571 | -8.28% |
| 56–64K | 13.1709 | 11.9891 | -8.97% |
| 64–72K | 13.2812 | 12.1089 | -8.83% |

无 profiler 的全量计数：

| 配置 | 第一轮 tokens / verifies，AL，tok/s | 第二轮 tokens / verifies，AL，tok/s |
|---|---|---|
| fixed16 | 2166 / 540，4.0111，70.3983 | 2166 / 545，3.9743，70.4736 |
| candidate8 | 2166 / 536，4.0410，72.1690 | 2166 / 533，4.0638，72.0833 |
| compact | 2214 / 541，4.0924，71.9510 | 2166 / 536，4.0410，70.6012 |

64K 请求级吞吐包含 prefill：fixed16 为 **41.395 / 41.101 tok/s**，fixed8 为 **41.967 / 42.195 tok/s**。总吞吐收益比 decode cycle 小，原因包括相同的长 prefill、HTTP/排队开销，以及不同输出轨迹和 verify 轮数；这里没有把整条请求延迟等同于 decode 时间。

fixed16 两轮分别有 **20/540、19/545** cycles 实际接受超过 7 个 draft tokens，证明截短会舍弃部分长链收益。fixed8 没有超过 7 个 accepted drafts，单轮最多提交 8 tokens。fixed8 的总体 AL 没有在这两个样本轮次下降，但输出不同且样本很少，不能据此声称截断对 AL 无影响。

一致性结果：fixed16 自身两轮相同 **6/9**；fixed8 **4/9**；compact **3/9**。fixed16-vs-fixed8 两轮均 **2/9**，最早跨请求分歧 index11，64K index142。baseline 也存在重复性差异，但这不能排除宽度引入的数值变化或状态问题。下一步需要固定 prefix/KV/candidate 的 forward replay 对比，不能凭现有端到端输出把差异全部归为旧噪声。

本地私有适配已通过 2 项 CPU 差分检查，含 48 组随机输入×3 宽度、token/survival 前缀、长度与来源；GPU native 契约共 65 项通过。实测只覆盖 serving concurrency1；private 截断没有作为生产功能发布。

完成与证据：

- [机器可读分析](r3/analysis.json)、[简明状态与结果](status.json)、[全模型原始目录](r3/artifacts/run/full-model/inputs.json)。
- [选链截断私有适配](candidate_width.py)、[CPU差分测试](test_candidate_width.py)、[实验driver](run_candidate8.py)、[分析器](analyze_candidate8.py)。
- [GPU native契约结果](r3/artifacts/run/full-model/gpu-native-contract.json)、[nsp/输出gate总结果](r3/artifacts/run/full-model/summary.json)。
- [固定源码snapshot](r3/source-snapshot.json)：`8a5128da0f657fde539ff4d1140f106798727395`，source bundle SHA256 `216dd6e5d9b81849938570706bbc155c453975dc7f756a50e4b43f1f592ce2e7`。
- Managed UUID `6e7e15f6-2926-4662-bd48-7198747f568c`，GPU `j-1794557831-977150`，terminal reconciled `2026-11-13T08:43:25.813788+00:00`。外层 Failed 来自严格 token gate；所有 42 项 nsp eval succeeded。controller/observer 也均终态，无活动副本。
- [回收收据](r3/transfer-receipt.json)：1619 文件、172875970 bytes；1618 项文件 SHA 已验证；压缩包33720277 bytes、SHA256 `fb7b0d5e1c07395ffde029677e7fb0ed98ac7da4dc71854531de58084e2e68f3`。
- r1 失败是私有 server PYTHONPATH 漏 `perf_hook`；r2 在模型加载前的 bootstrap guard 发现 `python -c` cwd 优先导致读生产 config。两者均零评测结果，不并入 r3；已有针对同一调用模式的 before/after 回归证据，资源全部结束并完成 managed reconciliation。

复算：

```bash
python3 acceptance/hybrid-spark-v41-candidate8-20261113/analyze_candidate8.py \
  acceptance/hybrid-spark-v41-candidate8-20261113/r3/artifacts/run/full-model \
  --output acceptance/hybrid-spark-v41-candidate8-20261113/r3/analysis.json
python3 -m unittest discover -s acceptance/hybrid-spark-v41-candidate8-20261113 \
  -p test_candidate_width.py -v
```
