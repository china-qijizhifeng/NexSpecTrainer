# Hybrid Spark V4.1 开销优化验收

本轮针对 DeNovo 8K-bin 分析发现的额外开销，保持 MTP 五步、target 最多验证十六步。

已落地 proposal CUDA Graph、预算简化和增量 prefill。H100 模块测量的 proposal + layout 开销下降约 89%，64K 分块 prefill 的历史 token 复制量减少 88.24%。但完整模型的 18 个 DeNovoSWE 前缀对照没有测出可靠的端到端收益，严格输出一致性验收未通过。融合 verify 默认关闭，compact verify 因 pinned Engram 的固定块限制提前拒绝开启。

后续 [完整模型 profile](profile/README.md) 已确认 verify 是主要瓶颈：同一 8×H200 allocation 上，64K proposal graph Hybrid 的整轮/verify 中位数为 13.2525/12.0019 ms，逐轮 verify 占比均值为 90.77%。proposal＋layout 的 CPU 提交从约 1.246 ms 降到 0.055 ms，整轮却只观察到约 0.080 ms 差别，大部分 CPU 工作原已与 GPU 重叠。约 89% 的轮次选择 cap=6，target 仍固定十六行；下一步应优先完成真实六行验证，再处理 MoE W4A16、mHC 和长上下文 indexer。本轮只完成归因，没有通过新的无损加速验收。

## 实现

- 固定预算的单请求或满预算直接计数，跳过 argsort/scatter；固定预算跳过原 AV 预算调度。
- 用独立 CUDA Graph 捕获 history anchor、ngram scan、置信度估计、链选择、verify IDs 与 layout；按 batch/shape 复用临时缓冲。
- 实验开关恢复 native target graph epilogue，把 cap-aware accept、bonus/output、原 native hidden→draft KV commit 和 Hybrid history commit 放进 target graph。完整模型输出一致性未通过，`fused_verify` 默认关闭。
- prefill 同 request/数组/撤回次数下只传增量；slot 重用、数组重建、缩短或 `retraction_count` 变化时重播种。弱引用不延长 request 生命周期。
- 实验代码为 `compact_verify` 建立六/十六 token 档位，保留完整候选链。完整模型暴露 Engram 固定块契约错误，交付配置在加载权重前拒绝开启；六步 target 减行尚未完成。

## H100 模块验证

固定镜像、1×H100 80GB、torch 2.10、Triton 3.6、CUDA 13。
原代码来自 `0ec794c0a506db753015a5eb2573232c59da463d`；优化测试输入逐文件 SHA256 记录在 [source-manifest](northjob-r1/source-manifest.json)。

- 原 suffix scan oracle 270 次、54 个 selection 场景、budget 与 history graph replay 均通过。
- 动态 slots/prefix/anchor/MTP/confidence/history 的 batch 1/4 图重放与 eager 精确一致。
- 512 个 native accept/cap/bonus/output/history 组合通过；cap 6→16→1→6 的 target epilogue graph 重放通过。
- 最终 28 个 CPU 测试通过，其中 12 个覆盖本轮 runtime 改动；64K/16chunks 累计只复制 65,536 tokens，原逻辑 557,056，减少 88.24%。这衡量的是历史 token 复制量，不是完整 prefill 耗时。
- pinned SGLang 十二文件 patch 的 pristine preflight/apply/idempotence 均通过；CPU 捕获迭代与 shape preparation 的契约测试覆盖 6/16 两档。该测试不运行模型，完整模型六步图捕获仍失败，详见下文。

下表为每轮 proposal + cap layout 的 wall time，五组各 100 次的组均值中位数。pool capacity 固定 69,632；context 是有效前缀长度。包含 GPU 计算与 Python 提交间隔，排除首次编译/图捕获。它不包含模型 forward、真实 TP、attention/KV 内容及 HTTP。

| Batch | Context | 原 eager ms | 优化 eager ms | 优化 graph ms | 降幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8192 | 1.1764 | 1.0527 | 0.1324 | 88.75% |
| 1 | 32768 | 1.2058 | 1.0545 | 0.1325 | 89.01% |
| 1 | 65536 | 1.2046 | 1.0818 | 0.1325 | 89.00% |
| 4 | 8192 | 1.2261 | 1.0665 | 0.1327 | 89.18% |
| 4 | 32768 | 1.2071 | 1.0653 | 0.1327 | 89.00% |
| 4 | 65536 | 1.2287 | 1.0650 | 0.1329 | 89.19% |

完整环境、raw samples、动态输入结果见 [runtime-results](northjob-r1/runtime-results.json)。GPU job `job-a3f5922a9822-20261113034255` 已 Completed，退出 0；精确 alias 删除后列表为空。

## 完整模型回归

同一 8×H200 allocation，固定官方 Flash-1017 权重、r4 calibrator、T=0 seed42、TP8/EP8、ctx69632、prefill4096、radix off、并发1。
从原121个前缀的每个8K bin按 ID取前两个，共18个；每请求最多输出256。r4 依次比较原 Hybrid、优化 static、优化 compact；r5 独立比较原 Hybrid 与默认 graph 配置，均走 `nsp eval`。本轮是前缀续写对照，没有测量 SWE 任务成功率，也没有证明与 target-only 输出一致。

首次 CPU 控制作业在传输阶段遇到 bundle ref 不匹配，未申请 GPU。`full-r2/` 在核对 compact 捕获契约后主动停止，GPU/副本均 Stopped 并完成 managed reconciliation，CPU controller Succeeded、observer Stopped；未把被取消的试验算作完整验收。随后使用独立 `full-r3/` 和快照 `a8a18a430f917b397fa4a17986620cae266da035`。原始失败与停止回执全部保留。

`full-r3/` 完成原实现的 18 个请求后，优化 static 在初始化 native draft sampler 时失败。恢复 verifier epilogue 后，旧调用把 `batch × 15` 的 verifier buffer 传给 `gamma=5` 的 sampler，真实构造函数的 shape 断言拒绝了它。修复后 Hybrid sampler 自行分配五步输出；static 从完整 verify IDs 读取候选，compact 单独填充十五步 verifier buffer。

[宽度回归](sampler-width-contract.json)执行固定版本的真实 worker 方法、factory 和 sampler 构造函数，确认旧接法失败、新接法在 batch 1/4 下保留五步 token/confidence 和六步 verify IDs。它不运行模型。512 个 CPU native accept/cap/bonus/output 场景及 pristine patch 三阶段检查再次通过。r3 GPU 和唯一副本终态 Failed，controller/observer 均 Succeeded，managed reconciliation 已确认释放。

修复后独立 `full-r4/` 使用冻结源码 `8941661e6c3d2015d8c59f09ddf34bb1ca52708c`，GPU Job `j-1794515649-578212`。相同 allocation 内重新测量三个实现，不复用 r3 吞吐数字。提交与实时状态见 [identities](full-r4/identities.json) 和 [latest-status](full-r4/latest-status.json)。

交付补丁只清理 patch 文件的空白上下文标记，应用后的十二个 SGLang 文件与 r4 测试逐字节相同；两个 patch SHA256 和重新应用回执见 [delivery-patch-identity](delivery-patch-identity.json)。


r4 原 Hybrid 和融合 static 的 18 条请求均由 nsp 成功完成。两者输出分别为 3995/4003 tokens、964/968 次 verify；逐请求 HTTP 耗时合计为 59.540/59.596 秒，内部调度间隔中位数为 12.999/12.932 ms。严格输出只匹配 12/18，六条首次分歧位于输出索引 40、71、80、81、88、170。相同输出的 12 条耗时为 37.643/37.573 秒，差别很小且为事后子集。以上不能证明端到端无损加速。

r4 compact 在第六步 target 图捕获中失败：`EngramHasher.forward` 断言 `6 != 1 × 16`；未进入请求测量。这是固定版本 Engram 缺少 ragged hash 支持，并非 n-gram proposal scan 的错误。原始失败栈、全部 nsp 回执及 795 项逐文件 SHA256 验证在 `full-r4/artifacts/`。GPU/唯一副本终态 Failed，controller/observer 及副本 Succeeded，managed reconciliation 已确认释放。

默认配置验证使用独立 `full-r5/`，冻结源码 `05f75d2345ef639fcf6fcca6e61d132a17470078`，在同一 allocation 中运行 `before` 和 `graph`。`graph` 只启用 proposal CUDA Graph、预算简化和增量 prefill，保留 eager verify。`fused_verify` 默认关闭；交付源码另增加 compact 配置的提前拒绝，不改变本轮使用的固定宽度路径，逐文件对照见 [delivery-vs-r5-source](delivery-vs-r5-source.json)。

两组 nsp 评测均成功完成，但外层严格输出 gate 仅匹配 12/18，因此 GPU 作业最终为 Failed。原始 nsp runs 为 `ev_e1e73007039842caae975c30` / `ev_b5df742fdfa6496a86629919`。

| 指标 | 原 Hybrid | 默认 graph |
| --- | ---: | ---: |
| 请求数 | 18 | 18 |
| 输出 tokens | 3985 | 3825 |
| verify 次数 | 982 | 909 |
| AL | 4.0580 | 4.2079 |
| nsp 完整 HTTP 测量窗口（秒） | 59.9036 | 58.8639 |
| nsp 输出吞吐（tokens/s） | 66.52 | 64.98 |
| 内部调度间隔中位数（ms） | 12.999 | 12.939 |

测量窗口缩短 1.74%，同时输出少了 4.02%，吞吐下降 2.32%；不能把它解释为加速。内部调度间隔含 CPU、GPU 和通信，不是纯 GPU kernel 延迟。

输出完全相同的 12 条请求均生成 2708 tokens，逐请求 HTTP 耗时合计 39.9182 → 39.9109 秒，基本没有变化。这个事后选取的子集只用于诊断，不能推广到全量。完整数据、统计范围与原始文件指纹见 [full-r5-analysis](full-r5-analysis.json)。

### 按初始上下文的 8K bin

每行仅两个前缀，按请求的初始上下文归组；这与上一轮按每次 verify 实际位置归组的 121 条全量分析口径不同。HTTP 耗时包含 prefill，吞吐使用该 bin 总输出 tokens / 逐请求 HTTP 耗时合计。64–72K bin 中本轮选中的前缀均为 65536 tokens。

| 初始上下文 | 原输出 / graph 输出 | 原 HTTP 秒 / graph HTTP 秒 | 原吞吐 / graph 吞吐（tokens/s） | 完全一致 |
| --- | ---: | ---: | ---: | ---: |
| 0–8K | 281 / 227 | 1.229 / 1.043 | 228.64 / 217.74 | 1/2 |
| 8–16K | 497 / 388 | 3.240 / 2.742 | 153.41 / 141.53 | 1/2 |
| 16–24K | 295 / 295 | 3.020 / 3.021 | 97.68 / 97.67 | 2/2 |
| 24–32K | 512 / 512 | 5.468 / 5.316 | 93.63 / 96.32 | 1/2 |
| 32–40K | 352 / 355 | 5.941 / 5.930 | 59.25 / 59.87 | 1/2 |
| 40–48K | 512 / 512 | 7.810 / 7.780 | 65.56 / 65.81 | 2/2 |
| 48–56K | 512 / 512 | 9.448 / 9.428 | 54.19 / 54.30 | 2/2 |
| 56–64K | 512 / 512 | 11.618 / 11.624 | 44.07 / 44.05 | 1/2 |
| 64–72K | 512 / 512 | 12.095 / 11.942 | 42.33 / 42.87 | 1/2 |

这些小样本记录没有证明任何上下文区间的稳定加速。

### 输出重复性与当前限制

相同输入、T=0/seed42 但不同 allocation 下，r3/r4/r5 原始 Hybrid 之间也仅 11–12/18 完整输出一致，见 [output-repeatability](output-repeatability.json)。基线自身的重复性问题尚未定位，不能将本轮六条分歧直接归因于优化，也不能据此放宽严格输出 gate。

后续 [两条短前缀诊断](divergence/README.md) 在同一服务内复现 target-only 的非重复性：每个前缀八次 T=0 请求分别产生四／六种输出。同步探针确认首次输出分歧已发生在 target logits；Hybrid 的候选、prefix 和 verify cap 完全相同时也会出现排名翻转。25,304 行 native／PyTorch argmax、159 次实际 Hybrid verify 和 18 条带探针 HTTP 输出核对均一致。具体 forward 算子与 KV 状态原因仍未区分，严格输出 gate 保持未通过；不能据此认定六条优化分歧均由同一原因造成。

proposal 微基准的收益尚未转化成完整 serving 收益。六步 target 减行仍需集成并验证 Engram ragged hash；融合 accept/commit 仍需定位完整模型的输出差异。这两项不属于已通过验收的优化。

## 最终检查与资源回执

- [pytest-final.log](pytest-final.log)：28 passed；[epilogue-final](epilogue-final.json)：512 个真实 patched native CPU 场景通过；[sampler-width-contract](sampler-width-contract.json)：真实 native sampler 的五步/十五步 buffer 契约回归通过。这些合成输入检查不替代完整模型验收。
- [implementation-sha256](implementation-sha256.json) 固定交付源码和补丁；[validation-final](validation-final.json) 汇总最终验证范围。
- r5 GPU Job `j-1794517048-193114` 和唯一副本终态 Failed，原因是输出一致性 gate；controller/observer 及全部副本 Succeeded。managed reconciliation 已确认释放。793 个文件已回收，其中 792 项通过逐文件 SHA256 校验，另一个是索引自身。
- r3/r4/r5 全部终态与归档指纹见 [resource-receipts](resource-receipts.json)。本轮没有遗留运行中的 GPU 作业。
