# Review 跟进状态

review 来源：`/Users/shom/Downloads/hybrid-spark-review-20261113/REVIEW.md`。
用户要求先提升性能、暂缓差分。本文件将代码实现、实测覆盖和未完成项分别记录；实现完成不等于数值无损验收完成。

| Review 项 | 当前处理 | 仍需完成 |
| --- | --- | --- |
| P0-1 校准数据退化 | 已用 121 条真实 greedy 轨迹重拟合；16 个 instance 合并同仓库/commit 的 fork 后为 15 个校准来源，四折 `nsp calibrate` 全部成功 | DeNovoSWE 总体高估已改善，单折长匹配仍有偏差；通用文本、代码编辑及 MTP STS 未覆盖 |
| P0-2 固定预算绕开 AV、cap D2H | 原生 AV 接入、432 个成本格和新旧校准三遍对照完成。单请求按最终 cap 降档使短 cap 宽图归零；cap 统计和 CSR 构建已融合。无阻塞 lookahead 也已完成 484 请求同卡对照，取消当前 cap 主机等待 | 精确降档 +0.55%、单独融合 +0.34% 的区间均跨零；无阻塞 lookahead 解码 −2.11%，提示就绪率仅 0.215%，继续默认关闭。多并发、DP 降档与稳定收益仍未验收 |
| P0-3 图外 accept/commit | 已把 accept、KV 注入和 Hybrid history 提交放入原生图内，并与融合 I/O 一起实测 | 机制差分和数值 gate 按用户要求暂缓，不宣称无损 |
| P0-4 sampling 让服务退出 | 非 greedy batch 回退到原生确定性 MTP；真实 T=0.7 请求完成 32 token、随后 greedy 请求完成 32 token，服务存活，逐轮原因 `non_greedy_batch` 已核对 | 混合 batch/更高并发 sampling 仍未测 |
| P1-5 验收口径 | 解码 event、完整请求日志估算和含 prefill 吞吐分开；r1 做 ABBA、每变体三遍。接受率按实际 cap 草稿槽位计分母 | 多并发、更多独立任务及稳定加速结论尚未建立 |
| P1-6 缺少逐轮决策遥测 | 已落盘并对账 24,571 个提交轮次；Hybrid 具备 source、candidate length、cap、survival 和 fallback reason | 静态 DSPARK 不导出 survival，报告为缺失；两边额外 overlap 尾轮已排除 |
| P1-7 scan 按池容量扫描 | 普通 scan 和独立 captured lookahead scan 均接受 scheduler 已知长度上界；完整模型 lookahead 对照已完成 | 缓存路径通过验收，但主机提示大多尚未就绪，未取得吞吐收益；并发 32/128 未测 |
| P2 设备价格、预算与 planner TP 同步 | 原生 AV 已接入设备标量和 planner 同步；实际回验的 prediction/theta 与变动预算证明进入自适应分支 | 固定预算捷径未因此获得多并发结论；尚无独立 serving 质量或稳定加速结论 |
| P2 compact 开销 | 双静态 6/16 行图、融合 pack/scatter、单 kernel cached extension proposal 均已实测 | verify forward 仍占整轮约 92%，其 indexer/MoE/mHC 热点仍需独立优化 |
| P2 代码与产物整理 | 每轮保留独立源码快照、输入指纹、managed Run 和逐文件校验回执 | 工作区尚未拆提交；原始产物未清理，不动用户 index 或已有数据 |

已有性能证据见 [r1](r1/RESULTS.md) 和 [r2](r2/RESULTS.md)。r2 在单个 64K 前缀上相对 r1 的 event 解码吞吐提高 1.63%，无 profiler 完整请求日志估算提高 0.42%；这不能跨 allocation 拼成新的 DSPARK speedup。

最新 [AV 档位优化](tier-optimization/README.md) 完成 484 个正式请求的 ABBA 对照，
以及 242 个正式请求的融合前后对照。短 cap 宽图归零，解码分别观察到 +0.548% 和 +0.344%，
不能跨实验叠加，尚未确认稳定加速。22 项 CPU 测试和 393 项 H200 算子检查通过；
全部模型请求经 nsp、相关作业及副本已终态，1,223 项归档文件指纹验证通过。

后续 [无阻塞 lookahead](lookahead-nonblocking-r9/RESULTS.md) 完成同一次 8×H200 上的 484 请求 new/old/old/new 对照：解码 357.480→349.935 token/s（−2.111%，来源聚类 95% 区间 −3.636%～−0.673%），HTTP −1.839%。两次重复均下降；64K 桶 −4.033%，四个未拟合来源 / 29 前缀 −1.044%（区间跨零）。每轮耗时 11.771→11.781 ms，每轮提交 token 4.208→4.122。

24,422 个新版提交轮次中，242 个 cold、24,128 个 unready，仅 52 个提示及时就绪，39 轮从 16 行降到 6 行。宽图比例由精确同步降档的 2.667% 增至 8.034%，其中 75.433% 实际 cap≤6。实现取消了 cap 等待，但不满足性能收益目标，默认仍关闭；confidence 读取时机与数值路径各自的影响尚未独立消融。R5 抓到的原生 AV 跨 rank 16/6 行分歧已由 source confidence 快照修复；R6 的 1,376 轮八卡决策一致，R9 每 rank 18 项 GPU 检查及两次 probe 通过。12 个 nsp eval、三个平台 Job 及全部副本均成功，managed 已终态，932 项归档文件 SHA 验证通过。R7 的镜像源文件预检失败、R8 的汇总契约失败保留原始回执；模型数值差分仍暂缓。

新的 [三遍吞吐对照](calibrated-perf-r1/RESULTS.md) 已完成：同一次 8×H200、121 前缀、三变体各三遍，共 1089 正式请求。新校准相对旧校准稳态解码 +0.68%（按来源聚类 95% 区间 −0.08%～+1.57%）、HTTP +0.65%；四个未拟合来源 / 29 前缀的解码 +1.22%（−0.19%～+3.07%）。新校准相对原生 DSPARK 解码 −1.22%。尚不能确认稳定解码提升。九遍正式和九次 warmup 的 nsp Run 全部 succeeded；GPU 外层最后在旧版 CPU 汇总器失败，离线修复仅改汇总，平台 Failed 原样保留。五个关联 Job 及副本全部终态，原始归档与 1715 项文件 SHA 校验通过。

本轮接受率实验固定旧校准器，保持 runtime 与 r2 相同；新校准参数单独交付。实验覆盖 121 个冻结前缀、16 个 DeNovoSWE instance、3,659–65,825 token、并发 1、T=0、seed 起点 42（逐请求 42+index）、最多 512 输出 token。开启决策遥测会增加 D2H，耗时只作诊断。实际接受率为 `accepted_drafts / Σ(verify_cap−1)`；原生 nominal 分母另外保留。按 native cycle 的真实 `ctx_len` 划分 8K bin。

接受率源快照：`d4f3c8edd4f2c6aca20c1db26d94fb4d4d7b7793`。
GPU 作业：`j-1794568802-960669`；managed UUID：`e55816f5-d63a-432a-92d6-936c0f262609`。
三个作业和各自副本均 Succeeded，472 个文件已回收、471 项逐文件 SHA256 验证通过。DSPARK 实际 cap 接受率 61.76%，Hybrid 60.21%；nsp AL 4.082→4.328（+6.03%）。Hybrid 的 2,456 个宽图轮次里 1,803 轮实际 cap≤6（73.41%），仍有保守选档成本。见 [接受率完整报告](acceptance-r1/RESULTS.md)。

代表性校准已完成，见 [最终报告](calibration/source-dedup/README.md) 和 [验证回执](calibration/source-dedup/verification.json)。四折 OOF 的 n-gram 平均预测可接受草稿数由 9.988 降至 6.123，实际 6.179；S5 由 0.699 调整到 0.470，实际 0.475。可加载的单文件是预先固定的 fold 0（11 个来源训练、4 个来源留出），其自身留出平均预测 5.904、实际 5.993；四折分数来自四个模型，不代表单文件在所有任务上均为 heldout。它使用本数据集原 validation split 拟合，后续 serving 回验属于集成验收，不能称为独立质量测试。

AV 成本来源快照为 `3d5df4a47b2fc9dbc3eb62602301faea5fa9a0cb`，runtime 与接受率快照相同，换用新的 fold 0 校准器。`nsp` 已补 native 专用 `ignore_eos`：仅成本采集显式设 true，真实接受率/AV 仍用 EOS；7 项 CLI/HTTP 测试通过，详见 [nsp 验证](av-cost/nsp-validation.json)。

成本矩阵已完成：9 个长度 × M1…16 × 3 遍，共 432 个请求、50,544 个稳态 host 步间隔，生成 9 张分上下文表与 1 张等权汇总表；原生 loader 和 planner 校验通过。分上下文表第三遍留出误差中位数 0.15%、P95 0.68%；汇总表为 1.70%/4.19%。等 bin M6/M16 成本为 11.659/13.075 ms，宽图增加 12.15%；64K 为 11.825/13.541 ms，增加 14.51%。这些是 host cadence，不能称为 GPU verify span。汇总表 SHA256 为 `1d31c2432200e3d256f481333d6922ab92eb279fd332e591d3323dd0fb06c88c`。成本来源只有 3 个独立 instance，16K 起 7 个 bin 来自同一轨迹。详见 [AV 成本报告](av-cost/RESULTS.md)。

真实 AV 已完成，来源快照 `2b67c2eb80802c12e07e9b6236b39f59aae45faf`，managed UUID `7b88997b-f941-4e0c-acb0-ede2028b2c0a`，GPU `j-1794583073-801878`。本轮只复用并重新校验冻结的 432 格成本，不重采或重拟合；313 份来源文件、模型、30 份 trainer/fitter/loader 文件、21 份 native 文件、镜像和 resolved config 均核对。9 个真实 EOS 请求输出 4,268 token、提交 1,056 个 verify cycle，nsp AL 为 4.042；原生预算为 5/15，图档位 6/16。新进程使用 worker/planner 的 None 默认值，不发送 force 命令；simulation 关闭，`predicted_step_ms/theta` 和变化预算共同证明进入自适应分支。

正式提交轮次的实际 cap 接受率为 3,228/5,530=58.37%；原生固定十五草稿位的 nominal 接受率为 20.38%，两种分母单列。968 轮使用 6 行图（91.67%），88 轮使用 16 行图（8.33%）；宽图里 63 轮实际 cap≤6（71.59%），滞后档位仍有成本。去除 7 个未提交 overlap 尾轮后，882 个 same-budget 稳态 host 步间隔的成本预测误差中位数 1.72%、P95 7.65%。完整按 8K ctx 分 bin 的结果见 [AV 成本与回验报告](av-cost/RESULTS.md) 及 [机器结果](av-cost/analysis.json)。

真实回验使用新的校准器、不同 allocation 和九个长度样本，与旧校准器 121 前缀的遥测运行条件不同，不能跨运行推断 AL 改善或吞吐 speedup。数值差分按用户要求暂缓。

此前控制 ACK 类型、HTTP null 重置、启动内置 warmup 时序三处驱动问题均已修复并保留失败回执；HTTP 契约与真实启动重放验证通过。r5 平台日志截断一段归档，使用 CPU 只读恢复，同原始整归档 SHA 完全一致；415 个文件回收，414 项逐文件 SHA 通过。GPU、controller、observer、CPU 恢复作业及全部副本均 Succeeded；managed 终态已 reconcile，见 [r5 资源回执](av-r5/resource-receipts.json)。r2/r3/r4 失败运行也均终态，分别见 [r2](av-r2/resource-receipts.json)、[r3](av-r3/resource-receipts.json)、[r4](av-r4/resource-receipts.json)。
