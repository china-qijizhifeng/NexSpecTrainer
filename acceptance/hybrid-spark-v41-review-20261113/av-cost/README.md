# 原生 AV 成本表

状态：**432 格 GPU 成本与真实 AV 回验均已完成**。十张表通过原生 loader/planner 和原始回执复核；r5 九请求的 serving AL 为 4.042，实际 cap 草稿位接受率 58.37%，91.67% 的正式轮重放六行图。完整结果、十张表链接、接受率分母与适用范围见 [RESULTS.md](RESULTS.md)；机器结果见 [analysis.json](analysis.json)。

## 采集范围

使用与接受率实验相同的 V4.1 Flash-1017、固定镜像和 8×H200，TP8/EP8、并发 1、上下文上限 69632、总 token 容量 98304、CPU Engram、full decode CUDA graph。Hybrid 使用原生 compact AV、`extra_budget_per_request=null`、图内 accept、融合 verify I/O；lookahead 关闭。解码日志间隔固定为 1000000，避免逐轮 stderr 格式化成本。

从冻结的 121 个 DeNovoSWE 前缀中，在九个 8K bin 各取 ID 排序后的第一个前缀。每个前缀分别测全部 M=1…16，三遍共 432 个请求，每个请求固定生成 128 token。预算顺序三遍分别升序、降序、升序，前缀顺序按遍轮转。第三遍独立留出，用前两遍拟合后测预测误差；随后用全部三遍生成最终表。没有把旧 profile 的 16 个 event 轮次拿来填表。

r3 成本请求用时约 31 分钟，模型加载和图预热另计；真实服务器独立启动。所有平台资源和串行窗口由父任务统一管理，不额外创建 GPU、controller 或 observer。

## M、cap 与图档位

- **planned M** 是原生 planner 查表的自变量：一个 anchor 加额外预算，即 `1 + budget`。每个 M 都单独发请求、保留其真实 host 步间隔。
- **实际 cap** 取决于候选链。M=16 时若只选到五个 MTP draft，cap 仍可为 6。请求级 `spec_cap_lens_histogram`、cap 总和和真实 verify 数保存在每个 cell；计数覆盖整个请求，包括计时窗口剔除的首尾步。主测量不开 `reqs` D2H，因此不宣称有稳态子窗口的逐步 cap。
- **graph key** 是实际重放档位。本次固定网格为 6/16：M≤6 重放六行，M≥7 重放十六行。每个稳态记录同时核对 `budget`、`verify_tokens_local` 和 graph key。M=7 的测量不是七行 target kernel 的测量。

采集用 `SGLANG_SIMULATE_ACC_LEN=1` 固定每步 KV 增量，使用 `nsp eval` 的 native `ignore_eos=true` 保证请求长度。它只控制成本条件，不提供接受率结论。`bootstrap-NOT-MEASURED.json` 是全 1 的十六 probe 占位表，只用于解除原生 `len(probes)<=1` 的 uniform verify-all 快捷分支；每次请求前通过原生 endpoint 强制预算，绝不把 bootstrap 当实测结果。

采集仅启用 `core,step_cpu_time`。`step_cpu_ms` 是相邻 host 观测的间隔，包含实际调度 cadence，**不是** CUDA event 的 GPU span。每个 prefill 的 null timing reset 将请求分开；逐请求丢前 8 步和末 2 步，每格保留至少 64 步。原生 overlap 最多允许一个未提交尾轮，依据 nsp 请求的 verify 数裁去并单列其 forward ID；内部 forward ID 缺失、更多尾轮或实际预算变化一律拒绝。

## 表格式与有效范围

原生 `SpsCostTable` JSON 使用 `sample_batch_tokens=[1,…,16]`、对应的 `sample_steps_per_sec` 和 `max_batch_tokens=16`。每个 probe 表示在该 **请求 M** 下的实测稳态步耗时倒数，成本从毫秒显式转为秒。先对每个 bin/M 的重复测量取中位数，再用等权 PAVA 去掉非单调噪声；保留原始值及修正值。各 M 未使用 6→16 的线性插值。

生成九张单 bin 表和一张等 bin 表。等 bin 表在秒域对九个 bin 赋相同权重求均值，再作单调拟合，适用于本次负载混合；它不等于原 121 个前缀的频率加权分布。原生 loader 没有上下文维度，也不会自动挑选单 bin 表。所有表限定 **num_running_reqs=1、M≤16、当前模型/镜像/图配置**；loader 会越界夹取，超出本范围的调用不因 loader 能读取而获验证。

不采用上游 off-diagonal profiler 的默认拟合器：它的 `mbin_w=64` 会把 batch 1 的 M=1…16 压成一个 M probe，丢掉图档位成本差。多并发 additive 表需要单独测量，当前不作声明。

## 运行与复算

在冻结源码根目录、已准备好的 GPU 作业环境内执行。`SOURCE`、`PROMPTS`、`PROMPT_MANIFEST`、`CALIBRATOR`、`OUTPUT` 由 managed controller 设置为固定绝对路径：

```bash
python acceptance/hybrid-spark-v41-review-20261113/av-cost/run_cost.py \
  --model /gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --prompts "$PROMPTS" --prompt-manifest "$PROMPT_MANIFEST" \
  --calibrator "$CALIBRATOR" --output-dir "$OUTPUT" \
  --repeats 3 --output-tokens 128
```

同一入口支持 `--preflight-only`，只核对模型/tokenizer/前缀/校准器来源、原生补丁和 nsp sampling schema，不启动服务器。输出目录必须不存在。成本与真实 AV 阶段共用同一份 `runtime-av/` 私有代码副本，归档时排除它。

续跑真实 AV 时追加 `--actual-only --resume-cost-dir /mnt/work/shom/training_runs/hybrid-v41-review-av-3d5df4a-r3/full-model`。该入口读取 `resume-cost-origin.json` 固定的已完成 r3 来源，逐格验证所有原始回执及表 SHA，核对模型/校准器/runtime/镜像后复制冻结产物到新的输出目录。只启动一个新真实服务器；不会重采 432 格或修改 r3 来源。

离线重拟合：

```bash
python acceptance/hybrid-spark-v41-review-20261113/av-cost/cost_table.py "$OUTPUT"
python acceptance/hybrid-spark-v41-review-20261113/av-cost/check_native.py \
  "$OUTPUT/tables/equal-bin-bs1.json" \
  --sglang-root "$OUTPUT/runtime-av/python/sglang" \
  --output "$OUTPUT/native-load-check.json"
```

`check_native.py` 使用原生 JSON loader，并从固定 native planner 文件编译其原样 CPU 预算函数，验证十六 probes、有限正耗时和不同 survival 下的预算变化；它不导入 CUDA runtime，也不模拟 serving 验收。

成本采集后会启动全新服务器，simulation 环境项不传入，forced budget 使用 worker/planner 的 None 初值，加载实测等 bin 表，运行九个前缀、每个最多 512 token 的真实 AV 回验。真实阶段不发送 force key。检查原生预测值等于实际加载的表、prediction/theta 证明走 adaptive 分支、预算至少有两种且出现小于 15 的选择、重放图档位符合预算；预测误差只用请求内预算相同的相邻稳态步。结果是 AV 接线与成本预测证据，不含 baseline 提速或数值差分结论。

## 本地验证

`cpu-contract.json` 的九项检查只使用合成时间：全部预算边界、M/cap/tier 区分、一个未提交 overlap 尾轮归因、内部缺步拒绝、错误预算/图档位/时间拒绝、完整 432-cell 拟合、第三遍留出、十张原生表回读、原生 planner 决策变化。合成表在临时目录用后删除，没有生成实测 SPS 产物。

`nsp-validation.json` 记录原生 `ignore_eos` HTTP 契约：true 时请求及两类 sampling 回执显式保存，默认 false 保持旧请求形状，OpenAI true 在 plan 阶段拒绝。七个 serving CLI 测试通过。

## 产物

- `experiment.json`：冻结源码、补丁、prompt、calibrator 与采集条件。
- `collection/r*-m*/requests.jsonl` 与 `native-records.json`：逐请求原始回执、原生逐步记录，保留预算与图档位。
- `cells.jsonl`：432 个实测 cell，含窗口、cap 直方图、尾轮剔除和 host timing。
- `fit.json`：原始/拟合成本、留出误差、表的适用范围和 SHA256。
- `tables/*.json`：十张原生 JSON 表，只有全 sweep 完成后才生成。
- `native-load-check.json`、`actual-av-validation.json`、`summary.json`：loader/planner 回读和真实 AV 回验结果。

GPU 资源、managed run 和所有副本已由父任务统一验收。r5 GPU、controller、observer 和只读运输修复 CPU 及全部副本均 Succeeded；415 个产物、414 项文件 SHA 与原始归档整体 SHA 通过，见 [资源回执](../av-r5/resource-receipts.json)。成本表与真实自适应路径接线已验收，尚无多并发、同 allocation baseline speedup 或数值差分结论。

## 首轮失败与控制契约修复

`av-r1` 在模型和图均加载成功后、第一条预算设置的响应校验处退出，尚无成本请求或实测表。原生 `/set_internal_state` 将 worker 的 `SetInternalStateReqOutput.updated` 聚合为布尔列表；首版入口误要求对象的 `updated` 字段，拒绝了成功的 `[true]`。原作业和副本已全部终态，保留失败回执；后续重试使用新源码与输出目录。

修复后的入口只接受非空且每项精确为 true 的列表，错误、空列表、false、数字及字符串均拒绝。ACK 后 GET `/server_info`，清空记录命令即时核对 `records=[]`。强制预算是原生 worker command，刻意不写回 server_args；接口不直接暴露 fraction，回执如实说明，并以每个后续请求的原生 `budget/M/graph key` 检查证明实际生效。`control-updates.jsonl` 保留各次命令与回读计数。`control-contract.json` 的六项真实 HTTP fixture 已通过，未修改原生调度或运行时。

r3 成本已完整完成，但真实阶段的 `dspark_force_budget_frac=null` 在 HTTP 层返回 400：`SetInternalStateReq.server_args` 是 numeric Dict，虽然下游 scheduler handler 支持 None，HTTP 请求无法传递它。新入口拒绝发送 null，使用全新进程默认值并验证真实 adaptive 分支。`control-contract.json` 已更新为十一项，覆盖 numeric schema 的真实 400、实际编排无 force 请求、固定预算拒绝验收，以及原生内置 warmup 在两次 server_info 之间留下记录的启动时序。启动 records 可非空；正式测量必须在 nsp warmup 后完成 clear ACK 和 `records=[]` 回读。分项诊断先持久化再决定是否拒绝，simulation 检查继续生效。[resume-contract.json](resume-contract.json) 记录 432 格原始回执重新计算的结果，不重新拟合成本。
