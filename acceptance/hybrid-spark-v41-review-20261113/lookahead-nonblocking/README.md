# 无阻塞 lookahead

完整 [R9 吞吐对照](../lookahead-nonblocking-r9/RESULTS.md) 已完成：同一次 8×H200、484 个正式请求，新版解码 349.935、精确同步降档 357.480 token/s，变化 −2.111%（来源聚类 95% 区间 −3.636%～−0.673%）。两次重复分别 −1.952% / −2.266%，64K 桶 −4.033%。这版消除了 cap 主机等待，但没有提升吞吐，继续默认关闭。

排除 overlap 尾轮，新版 24,422 个提交轮次中有 242 个 cold、24,128 个 unready，仅 52 个提示及时就绪（非冷轮次的 0.215%），实际短提示降档 39 轮。宽图占比由旧版 2.667% 升至 8.034%，宽图中仍有 75.433% 的 cap≤6。每轮耗时 11.771→11.781 ms，每轮提交 token 4.208→4.122；不能把去掉同步等同于吞吐改善。快照时机及数值路径各自的影响尚未独立消融，模型数值差分仍按用户要求暂缓。

八个 rank 各 18 项模块检查通过，两次 probe 的缓存路径和图宽一致且诊断已在正式测量前恢复。12 个 nsp eval、三个平台 Job 与全部副本均成功，managed 终态已记录，932 项文件 SHA 校验通过，见 [资源回执](../lookahead-nonblocking-r9/resource-receipts.json)。

将下一轮准确可见前缀的 n-gram 扫描前移到当前轮提交 accepted tokens 和 bonus 后，下一轮复用缓存。扫描图按 scheduler 的上下文上界裁剪，避免在 verify 图里扫描整个 history pool。

TP 主 rank 只查询上一轮 D2H event，不等待。提示通过已有请求广播的长度头传送：空请求每轮仍为一次 collective，非空仍为两次；启用原生共享内存 exchange 时复用其头。其他 rank 不以本地 event 的完成状态决定档位。

已就绪且长度 ≤5 才允许将原生 AV 宽档降为六行；未知、未就绪、过期均保留原生档位。budget、price、cap 仍由原生公式计算。lookahead 模式禁止回退到精确 cap 的阻塞 D2H。

R5 在模型里抓到原生 AV 分歧：同一轮 rank 0–5 为 budget=15、16 行图，rank 6–7 为 budget=5、6 行图；请求、缓存与 lookahead 提示相同。扩展请求头现在同时传送 source rank 已完成的 confidence CPU 快照及 generation，各 rank 从相同 FP32 位计算原生 AV。无有效快照时统一进入原生 no-history 路径，不查询 peer 本地 event。共享内存广播的 recv 行扩为 32 字段，字段按其非负 40-bit 契约编码。

缓存元数据包含请求、prefix 对象、pool generation、retraction 和 consume-once cycle。prefill、未捕获 acceptance、混合 sampling、batch 变化保守回退。三条 pinned ring entry 用完时只丢弃 CPU 提示，各 TP rank 仍产生并复用 GPU cache，不等待；回传前在 producer stream 上保存独立 device snapshot，避免后续 cache 写入覆盖。

冻结源码、镜像、模型、数据、校准、SPS 表、资源和命令见 `preparation.json` 与 `controller-inputs.json`。保留用户 HEAD/index，通过临时 index 与 `commit-tree` 冻结实验。

验收顺序：

1. 本地 30 项 CPU 合约测试通过；当前原生补丁覆盖 19 文件。
2. r2 的 8×H200 模块检查每 rank 14 项通过，包括 8K/64K committed prefix/cache、真实 D2H 就绪差异、stale generation、retraction、过期轮次和 prefix 替换。r3 增加 peer ring 满时缓存一致性的检查。
3. 模型对照设计为同一 allocation、TP8/EP8、并发一、新校准、新 SPS 表，121 个冻结 DeNovoSWE validation 前缀，最多 512 输出、真实 EOS，精确 cap 降档 / 无阻塞 lookahead 按 new/old/old/new 各跑两遍，第二遍输入反序。评测全部通过 nsp；r3 增加测量前的 512-token probe，正式测量前移除逐轮诊断。

模型输出数值差分继续暂缓。宽图减少和 AL 变化不作为吞吐加速的替代证据。最终结果写入 `RESULTS.md`，平台作业与副本全部终态后写入 `resource-receipts.json`。

r1 的模型 warmup 暴露已完成请求 slot 被释放为 None 的失效边界，已修复并补测试；见 [FAILURE.md](FAILURE.md)。[r2](../lookahead-nonblocking-r2/FAILURE.md) 完成 warmup 后在首个正式请求卡住，未取得吞吐对照。ring 满导致 rank 间缓存路径不同的代码缺陷已复现并修复，但 [r3](../lookahead-nonblocking-r3/FAILURE.md) 仍在无诊断的正式请求卡住。r3 的 traced probe 完成 512 token，各 rank 的 128 次图宽选择一致；这不能代替无诊断验收。[r4](../lookahead-nonblocking-r4/preparation.json) 仅诊断两个固定请求，内存记录在 watchdog 时一次导出，不用于吞吐结论。

[R4 结果](../lookahead-nonblocking-r4/RESULTS.md) 为 118/109 个真实 EOS tokens，但缺少 rank 文件。[R5](../lookahead-nonblocking-r5/FAILURE.md) 保留完整 8-rank 决策，证实 AV host budget/图宽分歧。[R6](../lookahead-nonblocking-r6/RESULTS.md) 的 16 个诊断请求全部完成，共 5,727 tokens；八个 rank 的 1,376 轮预算、价格、缓存路径和图宽完全一致。这仍不是吞吐对照。

[R7](../lookahead-nonblocking-r7/FAILURE.md) 在 CPU 预检发现新纳入补丁的共享内存文件与固定镜像版本不同，未创建 GPU Run。补丁已按镜像的精确源文件重新生成，保留其原生环境开关名称。后续 [R8](../lookahead-nonblocking-r8/preparation.json) 继续完整 484 请求对照，并增加原生共享内存扩展头的八卡验收，每个 rank 共 18 项检查。

[R8](../lookahead-nonblocking-r8/FAILURE.md) 的八卡模块验收及第一遍新版 121 个正式请求全部完成，但旧汇总器对每请求首轮的原生 no-history 记录强制读取成本预测，导致后续对照未启动。修复后的汇总器保留这些轮次的耗时与 token，单独统计 no-history；完整重放 121 请求通过，并与上一轮 242 请求对照的 5,895 个既有结果逐项一致。[R9](../lookahead-nonblocking-r9/preparation.json) 使用相同 runtime 重跑四遍完整对照。
