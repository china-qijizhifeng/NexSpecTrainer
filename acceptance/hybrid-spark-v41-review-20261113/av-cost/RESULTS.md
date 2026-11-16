# AV 成本表实测

**432 格成本测量与真实自适应 AV 回验均已完成。** 十张原生表通过 loader/planner 回读；逐格重新读取 nsp 和 native 原始记录后，432 个 cell 与 `cells.jsonl` 完全相同，共 50,544 个稳态 host 步间隔。r5 真实 AV 的九个请求生成 4,268 token，使用 1,056 个正式 verify cycle，AL 为 **4.042**，实际 cap 草稿位接受率为 **58.37%**。

等 bin 表测得 M=6 为 **11.659 ms/步**，M=16 为 **13.075 ms/步**，宽图增加 **1.416 ms，12.15%**。64K 前缀分别为 **11.825 / 13.541 ms**，增加 **14.51%**。该成本是相邻 host 观测的调度间隔，不能据此称 target verify 的 GPU span 为 11–13 ms，也不能把图档位成本差全部归因于某个 kernel。

## 测量与拟合

固定 V4.1 Flash-1017、8×H200、TP8/EP8、并发 1、compact AV、extension source、融合 accept/verify I/O、lookahead 关闭。九个 8K context bin、每 bin 一个冻结 DeNovoSWE 前缀、全部 M=1…16、三遍，共 432 个请求。每次固定输出 128 token，以 simulated AL=1 控制 KV 增长，逐请求丢首 8 / 尾 2 步；每格实际保留 117 步，没有未提交 overlap 尾轮。模拟采样不提供接受率证据。

每个 M 都独立测量。M 是 `1+budget`，图档位为 M≤6→6、M≥7→16；实际 candidate cap 另存于请求直方图。每个 bin/M 对三遍取中位数，等 bin 表先在秒域平均，再用等权 PAVA 保持成本非递减。最大 pooled PAVA 修正为 0.074 ms；原始值保留在 [fit.json](../av-r3/artifacts/run/full-model/fit.json) 中。

| 请求 M | 图档位 | 原始成本 ms | 拟合成本 ms |
|---:|---:|---:|---:|
| 1 | 6 | 10.865 | 10.865 |
| 2 | 6 | 11.313 | 11.313 |
| 3 | 6 | 11.532 | 11.532 |
| 4 | 6 | 11.637 | 11.637 |
| 5 | 6 | 11.732 | 11.659 |
| 6 | 6 | 11.585 | 11.659 |
| 7 | 16 | 13.036 | 13.035 |
| 8 | 16 | 13.034 | 13.035 |
| 9 | 16 | 13.053 | 13.053 |
| 10 | 16 | 13.063 | 13.058 |
| 11 | 16 | 13.052 | 13.058 |
| 12 | 16 | 13.061 | 13.061 |
| 13 | 16 | 13.084 | 13.075 |
| 14 | 16 | 13.074 | 13.075 |
| 15 | 16 | 13.073 | 13.075 |
| 16 | 16 | 13.069 | 13.075 |

用前两遍拟合、第三遍留出，144 个 cell 的相对误差为：

| 成本模型 | 中位数 | p95 | 最大 |
|---|---:|---:|---:|
| 各 bin 单独拟合 | 0.151% | 0.679% | 1.029% |
| 等 bin 共用表 | 1.696% | 4.195% | 4.853% |

这些是成本采集同一 allocation 内的重复测量误差。forced-budget 成本采集会绕过 `compute_verify_token_budget` 的 CPU 排序和查表，真实 AV 还要承担这部分工作。独立 allocation、真实接受/KV 增长下的误差见下文的实际 AV 回验。

## 上下文成本

| bin 起点 | M=6 ms | M=16 ms | 宽图额外开销 |
|---:|---:|---:|---:|
| 0 | 11.470 | 12.556 | 9.46% |
| 8192 | 11.448 | 12.572 | 9.81% |
| 16384 | 11.593 | 12.790 | 10.32% |
| 24576 | 11.654 | 12.942 | 11.05% |
| 32768 | 11.690 | 13.128 | 12.31% |
| 40960 | 11.709 | 13.327 | 13.82% |
| 49152 | 11.762 | 13.395 | 13.88% |
| 57344 | 11.781 | 13.458 | 14.24% |
| 65536 | 11.825 | 13.541 | 14.51% |

九个长度只来自三个 source instance；16K 起的七个长度来自同一条 podhmo trajectory。表覆盖了长度，但不构成九个独立 source task，也不能用九请求实际 AV 推广为完整 121 前缀的接受率。

在其他条件相同的理想比较下，等 bin 的宽图至少需要比浅链提高 12.15% 的每轮有效输出才能收支平衡，64K 时需要 14.51%。原生 planner 使用两轮前的 survival 选择预算，当前候选链即使变短也保留已选图档位，因此接上 AV 不保证所有短 cap 都重放六行图。下文实测仍有 63 个宽图短 cap；不能把图档位切换次数直接当作提速。

## 真实 AV 与接受率

r5 加载同一张等 bin 实测表，使用新校准器、simulation 关闭、ignore_eos=false、无 force 命令；worker/planner 的 None 初值由冻结源码指纹确认。所有 1,056 个正式轮都有原生 prediction，预测值与表逐项一致；预算实际为 5/15，对应 6/16 行图。正式请求前的 nsp warmup 完成后，clear ACK 与 `records=[]` 已读回。559 个 resolved runtime 字段与成本采集一致。

原始流有 1,063 个 forward，依据逐请求 nsp verify counter 排除 7 个未提交 overlap 尾轮，以下全部按 **1,056 个正式轮**统计：

| 指标 | 结果 |
|---|---:|
| 输出 token / 正式 verify cycle | 4268 / 1056 |
| serving AL | 4.0417 |
| 接受的 draft / 实际 cap 内 draft 位 | 3228 / 5530 |
| 实际 cap 草稿位接受率 | 58.37% |
| 原生 reported acceptance，固定 15 位分母 | 3228 / 15840 = 20.38% |
| 6 行图 | 968 轮，91.67% |
| 16 行图 | 88 轮，8.33% |
| 实际 cap=6 / cap=16 | 1031 / 25 轮 |
| 16 行图但实际 cap≤6 | 63 / 88 宽图轮，71.59% |
| 宽图短 cap 占全部正式轮 | 63 / 1056，5.97% |

实际 cap 接受率的分母为 `Σ(cap−1)`，排除 anchor 和未使用的候选位。原生 `spec_accept_rate` 按固定 width16 的 15 个 draft 位计数，即使本轮只给五个 draft 也计入 15，故同时保留原生 20.38% 及实际 cap 58.37% 两个口径。`spec_num_correct_drafts` 是验证器正确草稿计数，末轮长度截断使它不必与可见输出 token 严格对齐；AL 始终按可见输出/正式轮计算。

`cap>6` 必然重放宽图，因此宽图短 cap 的总数可由 `88−25=63` 精确得到，不需要逐步复制 cap 到 host。该测量关闭了逐请求 D2H，无法把每个宽图短 cap 归因到 MTP、extension、relay 未就绪或 generation 失效；不可补造来源分解。

| bin 起点 | 实际前缀 | token | 正式轮 | AL | cap 接受率 | 6/16 图轮数 | 宽图短 cap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6705 | 172 | 36 | 4.778 | 75.56% | 32 / 4 | 4 |
| 8192 | 12288 | 512 | 149 | 3.436 | 48.86% | 145 / 4 | 4 |
| 16384 | 20480 | 512 | 111 | 4.613 | 68.91% | 101 / 10 | 6 |
| 24576 | 28672 | 512 | 135 | 3.793 | 54.89% | 129 / 6 | 5 |
| 32768 | 36864 | 512 | 127 | 4.031 | 58.05% | 111 / 16 | 13 |
| 40960 | 45056 | 512 | 145 | 3.531 | 49.53% | 139 / 6 | 4 |
| 49152 | 53248 | 512 | 116 | 4.414 | 64.35% | 101 / 15 | 11 |
| 57344 | 61440 | 512 | 113 | 4.531 | 62.83% | 97 / 16 | 9 |
| 65536 | 65536 | 512 | 124 | 4.129 | 58.94% | 113 / 11 | 7 |

第一条请求在 EOS 停止；其余八条达到 512-token 长度上限。此表按输入前缀所属 bin 统计九个请求，并非在大量独立任务上估计各 context bin 的质量。

## 实际成本预测

正式轮内丢首 8 / 尾 2 步，只保留前后预算与图档位相同的相邻 host 步，共 882 个间隔。实测表对真实 AV 的相对预测误差为 **中位数 1.719%、p95 7.650%、最大 16.766%**。该口径已排除全部未提交尾轮；GPU driver 原始汇总用 888 个间隔，保存在原始回执中，最终采用离线 committed 窗口。

6 行图有 858 个合格间隔，中位数 11.669 ms；16 行图仅有 24 个，中位数 12.356 ms。后者分布稀疏、且多数宽图实际 cap 短，不适合与 6 行图作成本对照。正式宽窄图成本比较使用上文 432 格受控测量。host cadence 包含调度、CPU planner 及重叠时序，不等于 GPU kernel span；本轮未单独分解规划器耗时。

本次九请求没有相同 allocation、相同提示集的 DSPARK 对照，且与旧 121 前缀运行使用不同校准器、lookahead 和遥测配置；**不能用两个 AL 或 timing 相除报告提速**。已验收的是原生成本表与真实自适应路径接通，仍未完成多并发、MTP STS、端到端/解码基线对照及数值差分验收。

## 表与来源

- [等 bin 原生表](../av-r3/artifacts/run/full-model/tables/equal-bin-bs1.json)：SHA256 `1d31c2432200e3d256f481333d6922ab92eb279fd332e591d3323dd0fb06c88c`。
- 单 bin 原生表：[0](../av-r3/artifacts/run/full-model/tables/ctx-00000-bs1.json)、[8K](../av-r3/artifacts/run/full-model/tables/ctx-08192-bs1.json)、[16K](../av-r3/artifacts/run/full-model/tables/ctx-16384-bs1.json)、[24K](../av-r3/artifacts/run/full-model/tables/ctx-24576-bs1.json)、[32K](../av-r3/artifacts/run/full-model/tables/ctx-32768-bs1.json)、[40K](../av-r3/artifacts/run/full-model/tables/ctx-40960-bs1.json)、[48K](../av-r3/artifacts/run/full-model/tables/ctx-49152-bs1.json)、[56K](../av-r3/artifacts/run/full-model/tables/ctx-57344-bs1.json)、[64K](../av-r3/artifacts/run/full-model/tables/ctx-65536-bs1.json)。
- [逐格原始成本](../av-r3/artifacts/run/full-model/cells.jsonl)、[独立原始回执复核](resume-contract.json)、[机器可读成本汇总](cost-analysis.json)、[原生 loader/planner 回读](../av-r3/artifacts/run/full-model/native-load-check.json)。
- [实际 AV 完整分析](analysis.json)、[nsp 请求回执](../av-r5/artifacts/run/full-model/actual-av/measured/requests.jsonl)、[native 逐轮记录](../av-r5/artifacts/run/full-model/actual-av/measured/native-records.json)、[完成汇总](../av-r5/artifacts/run/full-model/summary.json)。
- 原始 source commit：`3d5df4a47b2fc9dbc3eb62602301faea5fa9a0cb`；calibrator：`f30e1653f277913c1cbecdbfff892551d13523a6bd3d705ada636c969fb799c4`。
- [r3 资源与归档回执](../av-r3/resource-receipts.json)：GPU `j-1794573035-899858`，所有 Job/replica 已终态，1,573 项文件 SHA 复核通过。GPU Job 最终 Failed，原因在成本完成后的真实 AV reset 请求，不能把该 Job 称为完整成功。
- [r5 资源与归档回执](../av-r5/resource-receipts.json)：source `2b67c2eb80802c12e07e9b6236b39f59aae45faf`，GPU `j-1794583073-801878`；GPU、controller、observer、只读运输修复 CPU 及全部副本均 Succeeded。415 个产物、414 项文件 SHA 通过，原始归档 SHA 为 `eb3ba25f4ffbac20c8254b904b0ba86552ee8f4c8d3448fa87e42a791db8450c`；运输截断的单个 chunk 通过 CPU 精确重建恢复，原归档整体验证通过。

原生 JSON loader 没有 context 维度；它不会自动切换单 bin 表。所有表限定并发 1、M≤16、当前镜像/模型/图配置。尚无多并发测量、同 allocation baseline 提速或数值差分结论。

## 历史失败与续跑修复

r3 重启真实服务器后，`dspark_force_budget_frac=null` 被 HTTP 请求结构拒绝，尚未发送实际 AV 请求。scheduler 内部 handler 接受 None，但 HTTP `SetInternalStateReq.server_args` 只允许数字，null 无法到达 handler。

修复以全新 worker/planner 的 None 默认值开始，不向真实阶段发送 force key。新的 `--actual-only --resume-cost-dir` 入口只复用固定 r3 来源：313 份文件 SHA、432 格原始回执重建、模型 config/index 与 weight shard size/mtime fingerprint、30 份 trainer/fitter/loader 源码、21 份 native 文件、镜像和 resolved server config 都要匹配。它不重拟合、不重采、不会使用 bootstrap 表。

实际验收要求 simulation 关闭、ignore_eos=false、原生 prediction 与表完全一致、`predicted_theta` 存在、至少两种预算且含 budget<15。原生 forced 分支不会填写 prediction/theta；新进程来源和逐步分支证据共同证明实际使用自适应预算。fraction 本身没有原生 readback 字段，报告不补造该字段。[HTTP fixture](control-contract.json) 已覆盖 numeric schema 拒绝 null、actual 编排只发送 clear，以及固定预算拒绝验收。

r4 的来源、镜像、模型、runtime 和 resolved config 检查均已通过，但启动检查错误地要求最初的 decode records 为空。原生服务器在 HTTP 启动后自发请求 8 个 warmup token；日志显示 14:31:49 首次读 server_info，14:31:50 内置预热进入 verify 后第二次读取触发检查失败。入口现已允许并保存启动记录，nsp warmup 完成后再通过 clear ACK 和空集读回隔离正式请求。分项状态和第二次完整 server_info 都会在检查前写盘；11 项 HTTP fixture 已覆盖此时序，仍严格拒绝 simulation。r4 未发送正式测量请求，不提供接受率结果。
