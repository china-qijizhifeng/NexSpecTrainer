# V4.1 Hybrid Spark 性能归因

**verify 已是当前主要瓶颈。** 同一 8×H200 allocation、DeNovoSWE 64K 前缀下，proposal graph Hybrid 的整轮中位数为 **13.2525 ms**，verify 为 **12.0019 ms**；逐轮 verify 占比的均值为 **90.77%**。其中 target forward 为 11.9735 ms，verify preparation 约 0.0195 ms。主要成本在模型验证计算。

proposal graph 将 proposal＋layout 的 CPU 提交时间从约 1.246 ms 降到 0.055 ms，完整模型每轮却只观察到约 0.080 ms 的差别。CPU 提交与 GPU 执行重叠，节省的 CPU 时间不能直接当成端到端收益。下一步优先减少实际 target 验证行数，再处理 verify 内的 MoE、mHC 与长上下文 indexer。

这轮完成了性能归因，**没有完成新的无损加速验收**。三种实现的输出仍不完全相同，单轮性能变化也没有经过随机顺序重复实验。生产 runtime 没有因本轮 profiling 而修改。

![同一 allocation 的上下文扫描与 64K 分阶段耗时](stage-profile.png)

## 64K 的时间花在哪里

以下为 rank 0 的 16 轮 CUDA event 中位数，单位 ms。每项分别取中位数，不能要求各项严格相加等于整轮。events 是 current-stream elapsed，包含依赖等待和提交空隙，不能解释为纯 kernel busy。

| 阶段 | DSPARK | 原 Hybrid | proposal graph Hybrid |
| --- | ---: | ---: | ---: |
| 整轮 | 11.4898 | 13.3320 | 13.2525 |
| Draft | 0.8829 | 0.9056 | 0.9097 |
| Hybrid proposal | — | 0.18312 | 0.14296 |
| Hybrid layout | — | 0.04728 | 0.00294 |
| Verify（含下面两项） | 10.5697 | 12.0010 | 12.0019 |
| ↳ Target forward | 10.5410 | 11.9716 | 11.9735 |
| ↳ Verify preparation | 0.01979 | 0.02026 | 0.01946 |
| Accept | 0.00294¹ | 0.04170 | 0.03974 |
| Hidden → draft KV commit | 已折入 target 图¹ | 0.10235 | 0.09939 |
| Hybrid history commit | — | 0.00539 | 0.00530 |
| Engram history commit | 0.00531 | 0.00517 | 0.00501 |
| Verify / cycle，逐轮比值的均值 | 91.97% | 90.17% | 90.77% |

¹ DSPARK 使用六行验证，accept/hidden commit 的部分工作已在 target CUDA Graph epilogue 内；表中的 accept 是图外包装耗时。Hybrid 使用十六行验证，融合 epilogue 关闭。因此 DSPARK/Hybrid 的 verify 差不能全部当成验证宽度的纯因果效应。

64K 下原 Hybrid 相对 DSPARK 每轮多 1.8422 ms，其中 verify 多 1.4314 ms，约占增量的 78%。图外 accept/hidden commit 也有成本，但无法解释主要差距。

### 为什么 proposal 微基准的收益没有变成 serving 收益

| 64K 指标 | 原 Hybrid | proposal graph Hybrid |
| --- | ---: | ---: |
| Proposal CPU 提交，中位数 ms | 0.97294 | 0.05171 |
| Layout CPU 提交，中位数 ms | 0.27298 | 0.00356 |
| 整轮 CPU 提交，中位数 ms | 4.2646 | 2.8950 |
| Proposal＋layout stream elapsed，中位数之和 ms | 0.23040 | 0.14590 |
| 整轮 stream elapsed，中位数 ms | 13.3320 | 13.2525 |

CPU 提交减少约 1.19 ms，而 GPU stream 上 proposal＋layout 只减少约 0.0845 ms，整轮只差约 0.0795 ms（0.60%）。这与异步重叠一致：原先相当多的 Python 工作在 GPU 执行 draft/模型计算时已被隐藏。

本次顺序测量能说明成本结构，尚不足以将不到 0.1 ms 的差别宣称为稳定加速。继续优化 proposal 可以减轻 CPU 压力，但在当前并发 1 场景中已不是主要性能来源。按当前阶段分解，即使消除约 0.146 ms 的 proposal＋layout，也远少于让约 12 ms 的 verify 降低 10% 所对应的约 1.2 ms；后者只是敏感度计算，并非已测收益。

## 每 8K context bin

每 bin 仅一个固定真实前缀，三种实现每个 rank 均保留 16 轮。下表为 rank 0 中位数，单位 ms；上下文是请求初始 prefix，生成过程中继续增长。全部原始样本均保留。

| 初始 bin | Prefix tokens | DSPARK 整轮 / verify | 原 Hybrid 整轮 / verify | Graph Hybrid 整轮 / verify |
| --- | ---: | ---: | ---: | ---: |
| 0–8K | 6705 | 11.0842 / 10.1602 | 12.4880 / 11.1523 | 12.4578 / 11.2123 |
| 8–16K | 12288 | 11.0851 / 10.1598 | 12.5447 / 11.2076 | 12.4628 / 11.2192 |
| 16–24K | 20480 | 11.2276 / 10.3033 | 12.7200 / 11.3968 | 12.6259 / 11.3886 |
| 24–32K | 28672 | 11.2624 / 10.3406 | 12.8193 / 11.4795 | 12.7367 / 11.4963 |
| 32–40K | 36864 | 11.3607 / 10.4244 | 13.0421 / 11.7002 | 12.9293 / 11.6894 |
| 40–48K | 45056 | 11.3809 / 10.4609 | 13.1249 / 11.7801 | 13.0201 / 11.7667 |
| 48–56K | 53248 | 11.4521 / 10.5266 | 13.2092 / 11.8900 | 13.1457 / 11.9060 |
| 56–64K | 61440 | 11.4121 / 10.4793 | 13.2463 / 11.9136 | 13.1849 / 11.9366 |
| 64–72K | 65536 | 11.4898 / 10.5697 | 13.3320 / 12.0010 | 13.2525 / 12.0019 |

8 ranks 的整轮中位数最大跨度约 0.0161 ms，未观察到某一 rank 的常态整轮中位数明显偏慢。64K graph 整轮 p10/p90 为 13.0582/14.0986 ms，verify 为 11.8338/12.8573 ms；单个中位数不能代表尾延迟。

两处需要特别保留的采样边界：

- **Graph 12K 的第一个采集轮（capture index 9）异常。** rank 0 整轮 146.0187 ms，draft forward 134.4445 ms，verify 仍为 11.2360 ms。rank 0/2/4/6 有相同长等待；其 CPU draft forward 提交仍约 0.46 ms。scheduler 同轮记录 146.0565 ms（`graph/server.log:1570`）。16 轮整轮均值因此变为 20.8095 ms，verify 逐轮占比均值降到 84.86%，中位数仍为 90.03%。仅作敏感度检查，排除该轮后其余 15 轮均值为 12.4622 ms，verify 占比均值为 90.01%。正式分析保留全部 16 轮；该档没有 kernel trace，不能进一步把长等待归为编译、图捕获或某个具体算子。
- **原 Hybrid 的 0–8K 档跨两个请求。** 首个请求 EOS 较早，采到 14 轮；沿用同一冻结前缀继续请求补齐 2 轮。补样没有重新跳过八轮，首个补样轮 draft/prepare 有额外开销。请求边界、两次 nsp 回执和所有样本都保留；该档不是无边界的单请求稳态样本。

这些边界不改变 64K 的瓶颈判断，但阻止将所有 bin 都概括为同一个平均占比。

## Verify 内的 kernel

短上下文和 64K 各采集 12 轮 rank-0 CPU/CUDA trace，丢掉前两轮及末轮，每份分析 9 轮。通过 CUDA launch correlation 关联阶段；六份 trace 的关联覆盖率为 99.6978%–99.7297%。分析器只用 CPU `user_annotation` 关联 launch，GPU `gpu_user_annotation` 单独统计执行范围，避免同名范围导致轮次翻倍。

下表是 **target forward 内各类 kernel 的累计时间 / 保留轮数**，单位 ms/轮。不同 stream 可以重叠，类别不能相加成关键路径，也不能把整列除以整轮时延当作互斥占比。分类按 kernel 名称，`matrix` 包括其余线性层，不全是 MoE。

| 类别 | DSPARK 64K | 原 Hybrid 64K | Graph Hybrid 64K | Graph Hybrid 6.7K |
| --- | ---: | ---: | ---: | ---: |
| 其他矩阵计算 | 2.8246 | 2.9030 | 2.8971 | 2.8955 |
| MoE W4A16 GEMM | 1.9083 | 2.5454 | 2.5406 | 2.0651 |
| mHC | 1.5801 | 1.7599 | 1.7608 | 1.7568 |
| 通信 | 1.1836 | 1.3978 | 1.4004 | 1.4913 |
| 稀疏 attention | 0.8898 | 1.1493 | 1.1495 | 1.1513 |
| Indexer | 0.5628 | 1.0978 | 1.0979 | 0.2739 |
| MoE routing / activation | 0.8915 | 0.9381 | 0.9402 | 0.9117 |
| Quant / norm / RoPE | 0.7161 | 0.7848 | 0.7867 | 0.7857 |
| Engram / hash | 0.0178 | 0.0194 | 0.0196 | 0.0196 |

具体热点与改动位置：

- **MoE W4A16 小行数 GEMM**：CUTLASS SM90 mixed-input 两个 GEMM 合计约 2.54 ms/轮；其余矩阵计算约 2.90 ms/轮。应针对实际 routed-expert 的 M/N/K 与 token 分布调参。本轮没有硬件计数器，不能断言它们纯粹受算力或带宽限制；跨请求路由也不同，不能把 MoE 的短/长上下文差全部归为 context 长度。
- **Indexer 的长上下文扫描**：`_fp4_index_logits_paged_balanced_kernel` 是显著热点，graph 的 indexer 类从 0.274 增到 1.098 ms/轮，稀疏 attention 类却约维持 1.15 ms。应优先研究 paged balanced kernel 的 query 行数、tile/split 和中间 logits/top-k，而不是默认长上下文成本都在 attention。九轮 trace 只能支持当前样本的趋势。
- **mHC 的多次小 kernel**：`_hc_mix_stats_partial_kernel`、`_hc_mix_stats_reduce_kernel` 与 `hc_split_sinkhorn_kernel` 频繁出现。固定源码 `_mix_stats_impl` 在 Hopper 上的 fused stats 条件只覆盖 M=1，或具备 bf16 parts 的 M≥32；验证的 M=6/16 没进入该路径。现有 `hc_mix_stats_sinkhorn` 可以合并 reduce/Sinkhorn，但其源码明确指出 Triton transcendental lowering 与 TileLang 不同。不能只扩大开关范围便当成无损优化；需固定归约与数值契约并做真实输出验收。
- **通信**：整轮 top-kernel 中 FlashInfer `allreduce_fusion_kernel_oneshot_lamport` 约 88 次/轮。mHC 的 fused all-reduce epilogue 在固定模型源码只覆盖 TP2/TP4，且相关模型分支受 Blackwell 条件限制；当前 H200 TP8 不能只改支持列表就启用。
- **Engram gather/hash**：命名能直接识别到的 target kernel 累计约 0.02 ms/轮，未显示为主要成本。不能仅凭 `placement=cpu` 就将其判为主瓶颈，也不等于已经独立证明全部主机映射访存都无额外成本。

64K trace 的 rank-0 GPU annotation 整轮中位数分别为 DSPARK 11.574、原 Hybrid 14.061、graph 13.999 ms；无 kernel 执行区间并集约 0.739/0.902/0.812 ms。trace 比 events 更慢，存在 profiling 扰动和路由差异，应只用于归因。无 kernel 区间包含依赖、图节点间隙等，不全是可通过减少 CPU 工作消除的时间。

固定上游源码及指纹见 [manifest](upstream/manifest.json)。mHC 模型分派逻辑复用上一轮同 commit 的 [deepseek_v4_mhc.py](../divergence/upstream/deepseek_v4_mhc.py)，kernel 实现见 [mhc.py](upstream/kernels/ops/layernorm/mhc.py)。

## 下一轮优化路线

| 顺序 | 改动 | 本轮依据 | 验收要求 |
| --- | --- | --- | --- |
| 1 | cap=6 时真实执行六行 target；保留十六行长链档 | graph 无 profiler 475/533 轮为 cap=6，占 89.12%，但全部走十六行 target | 先解决 Engram/hash 与验证布局契约；位置、KV、候选、cap、accept/bonus/commit 一致；用实际模型证明 forward 行数下降 |
| 2 | H200 上 M=6/16 的 mHC stats/reduce/Sinkhorn 路径 | 约 1.76 ms/轮累计 kernel 时间，小行数未进入现有 Hopper fused stats 分支 | 独立算子数值对照与受控 forward replay；不以扩大 tolerance 代替 token gate |
| 3 | MoE W4A16 小 M 调参；64K indexer 的 tile/split/query 行数优化 | MoE GEMM 约 2.54 ms，indexer 约 1.10 ms；后者随 context 明显增长 | 固定 token、专家路由或 index selection，先隔离测量，再跑完整 nsp 对照 |
| 4 | 恢复可验证的 accept/hidden commit 融合 | 图外 accept＋hidden commit 约 0.139 ms/轮，CPU 提交约 1.20 ms，但很大部分能重叠 | 首先通过已有输出一致性诊断；随后以整轮而非 CPU 提交时间验收收益 |

cap=6 的 89% 是机会大小，**不是预计加速比例**。固定宽度模型中的权重读取、通信和部分矩阵路径不会随行数线性缩放，六/十六行还存在图内收尾与路由差异。不能按 16→6 就宣称减少 62.5% 时延。

现有 `compact_verify` 曾在真实六行图捕获时失败：`EngramHasher.forward` 仍读取 `draft_token_num=16` 并要求 `num_tokens == batch_size × block`，实际传入六行。batch=1 的短档可以研究独立六行元数据；混合 cap 的多请求则需要请求行映射或分组。两者都须同时核对 positions、Engram 历史、KV 索引和图 padding。现有实验路径还用 `lens.cpu().tolist()` 决定 host graph 档位，逐轮 D2H 同步可能吞掉收益；应把图选择与同步成本一起测量。本轮 profile 时该开关在配置入口拒绝启用。后续 [compact 实现与验收](../../hybrid-spark-v41-compact-20261113/README.md) 已打通真实六行图，但未通过严格输出 gate，且没有稳定吞吐收益；目前保留显式实验开关，默认关闭。

还应将额外 target 成本纳入链预算。64K 无 profiler scheduler 中，graph/DSPARK 每轮中位数约 13.1857/11.4257 ms，增加约 15.4%；该请求 AL 仅从 3.8209 增到 4.0635，约 +6.35%。按 `decode time / token ≈ cycle time / AL`，当前接受长度增幅不足以抵消每轮成本。两者输出不同，这只用于提出代价模型：真正启用十六行档前，应让预计新增提交 tokens 的收益覆盖实测验证成本，而不是仅最大化 AL。compact 未完成前，缩短逻辑 cap 本身不会减少固定十六行 forward。

## 方法与结果边界

- 同一个 8×H200 节点 `lg-cmc-gpu-1328.host.lg.shzhisuan.com`，TP8/EP8、并发 1、ctx 69632、chunked prefill 4096、radix off，T=0/seed42，原生 DSPARK MTP 五步。固定官方 Flash-1017 权重、r4 calibrator 及镜像 digest `03a08910ead2720094402c9bc36fa896611a60e48b6ffb026f0ca6be3a9fd298`。
- 原实现源码为 `0ec794c0a506db753015a5eb2573232c59da463d`；r2 冻结源码为 `0d2340e5e31a303d37fe558c608e08f881375bf4`。graph 仅启用 proposal graph、预算简化和增量 prefill，`fused_verify=False, compact_verify=False`。私有 AST instrumentation 只作用于本轮复制的 runtime，图捕获内部不插入阶段计时。
- 从原 121 个 DeNovoSWE 冻结前缀的每个 8K bin 按 ID 取第一条，事先固定九条，未按模型输出来选择。九个前缀来自三个 instance，多数长上下文来自同一 instance 的不同截断。每请求最多输出 256 tokens，允许真实 EOS；不测完整 SWE 成功率。
- 每变体先独立 warmup 和九条无 profiler 请求，再每 bin 跳八轮、采十六轮 events；短上下文和 64K 各采十二轮 trace。216 个 events 文件覆盖 3×9×8 个 rank/bin，合计 3456 个 rank-cycle 记录；六份 trace 共保留 54 轮。40 个独立 nsp eval 均 succeeded（13/14/13，原 Hybrid 多一次短请求补样）。
- 无 profiler scheduler 整轮中位数与 events 差约 0.04%–0.76%，支持常态耗时量级；两组不是同一个输出轨迹，不能当作严格的 instrumentation overhead 对照。三变体按 DSPARK→before→graph 顺序执行，没有随机 ABBA，不能排除顺序、温度及路由差异。
- 九条无 profiler 请求的 DSPARK/before/graph 分别输出 2166/2222/2166 tokens，verify 547/552/533 次，AL 3.9598/4.0254/4.0638，逐请求 HTTP 时间合计 29.7908/30.8423/30.5707 秒。DSPARK/before 输出仅 1/9 完全相同，before/graph 为 6/9；两对均各有 8/9 等长。等长仍不等于相同专家路由或固定工作量。
- [输出差异诊断](../divergence/README.md) 已在 target-only 复现非重复性，且首次差异出现在 target logits；具体 forward 算子与 KV 状态原因尚未区分。本轮没有放宽 strict token gate，也没有把 profiling 请求的吞吐当作 serving 性能。

## 复算与资源回执

主要机器可读结果为 [r2/analysis.json](r2/analysis.json)，保留每 bin 的阶段分布、CPU 提交分布、请求边界、最慢轮、跨 rank 数据、kernel sum/union 及输入 SHA256。图左侧采用中位数，右侧 64K 堆叠采用均值，标注占比是逐轮比值的均值。

```bash
python3 acceptance/hybrid-spark-v41-opt-20261113/profile/summarize_profile.py \
  acceptance/hybrid-spark-v41-opt-20261113/profile/r2/artifacts/run/full-model \
  --output acceptance/hybrid-spark-v41-opt-20261113/profile/r2/analysis.json
python3 -m unittest discover \
  -s acceptance/hybrid-spark-v41-opt-20261113/profile \
  -p test_analyze_profile.py -v
uv run --quiet --no-project --with matplotlib python \
  acceptance/hybrid-spark-v41-opt-20261113/profile/plot_profile.py \
  acceptance/hybrid-spark-v41-opt-20261113/profile/r2/analysis.json \
  --output acceptance/hybrid-spark-v41-opt-20261113/profile/stage-profile.png
```

三项分析回归通过，覆盖多 stream 重叠区间、异步 launch 关联、CPU/GPU 同名 annotation、嵌套阶段。最终校验范围见 [validation.json](validation.json)。

r1 因原 Hybrid 首条请求 EOS 较早、采样不足而外层失败，仅完成 DSPARK profile；GPU/副本 Failed，controller/observer Succeeded，managed reconciliation 已释放。原始部分结果保留在 `r1/`，未与 r2 拼接比较。

r2 managed run 为 `d34727bd-9207-4ef7-bdfe-b552e52c6853`，GPU job `j-1794547263-86169`、controller `j-1794547074-632610`、observer `j-1794547075-379275` 及唯一副本全部 Succeeded；GPU 在 `2026-11-13T05:44:06.732916+00:00` 完成终态 reconciliation。本轮没有运行中的 GPU 遗留。1562 个文件已回收，索引内 1561 个文件的逐项 SHA256 已核对，归档为 34,119,523 bytes，SHA256 `3fff20d52227eea6b58da265e34390755fa46b2a5ec3fad91f6a6eb81ccb92ab`。原始身份、终态与释放记录见 [identities](r2/identities.json)、[latest-status](r2/latest-status.json)、[managed run](r2/artifacts/run/run.json) 和 [transfer receipt](r2/transfer-receipt.json)。
