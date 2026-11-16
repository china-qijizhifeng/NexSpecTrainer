"""Render the measured comparison after complete receipt recovery."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "artifacts/run/full-model"
data = json.loads((HERE / "analysis.json").read_text())
resources = json.loads((HERE / "resource-receipts.json").read_text())
assert data["state"] == "completed" and resources["all_terminal"]


def percent(value):
    return f"{100 * value:.2f}%"


def change(value):
    return f"{100 * (value - 1):+.2f}%"


def table(population):
    rows = ["| 变体 | 输出 token | verify 轮 | AL | cap 接受率 | 解码 token/s | HTTP token/s | 宽图占比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("dspark", "DSPARK"), ("old", "旧校准 Hybrid AV"), ("new", "新校准 Hybrid AV")):
        r = data["populations"][population][key]
        rows.append(f"| {label} | {r['output_tokens']} | {r['verify_cycles']} | {r['nsp_al']:.3f} | "
                    f"{percent(r['cap_acceptance_rate'])} | {r['decode_tokens_per_second']:.2f} | "
                    f"{r['http_tokens_per_second']:.2f} | {percent(r['wide_graph_fraction'])} |")
    return "\n".join(rows)


def comparison(population):
    lines = ["| 对比 | 解码变化 | 来源聚类 bootstrap 95% | HTTP 变化 | AL 变化 |",
             "|---|---:|---|---:|---:|"]
    for key, label in (("new_over_old", "新 / 旧校准"), ("new_over_dspark", "新 / DSPARK")):
        r = data["comparisons"][population][key]
        ci = r["source_cluster_bootstrap_95_percent"]["decode_tokens_per_second"]
        lines.append(f"| {label} | {change(r['ratios']['decode_tokens_per_second'])} | "
                     f"{change(ci[0])} 至 {change(ci[1])} | {change(r['ratios']['http_tokens_per_second'])} | "
                     f"{change(r['ratios']['nsp_al'])} |")
    return "\n".join(lines)


all_compare = data["comparisons"]["all_validation"]["new_over_old"]
heldout = data["comparisons"]["fold0_heldout"]["new_over_old"]
new = data["populations"]["all_validation"]["new"]
all_ci = all_compare['source_cluster_bootstrap_95_percent']['decode_tokens_per_second']
heldout_ci = heldout['source_cluster_bootstrap_95_percent']['decode_tokens_per_second']
if all_ci[0] > 1 and heldout_ci[0] > 1:
    finding = "本次分配上的全量和留出来源均观察到解码吞吐提升。"
else:
    finding = "本次未确认新校准带来稳定的解码吞吐提升；应结合留出来源与重复间差异判断。"
text = f"""# 新校准器 DeNovoSWE 吞吐实测

{finding}

新校准相对旧校准的全量稳态解码吞吐变化为 **{change(all_compare['ratios']['decode_tokens_per_second'])}**，
fold0 未见过的四个来源 / 29 个前缀为 **{change(heldout['ratios']['decode_tokens_per_second'])}**。
全量 HTTP 吞吐变化为 **{change(all_compare['ratios']['http_tokens_per_second'])}**。
具体重复差异和聚类区间见下表，不能只用 AL 的变化推断吞吐。

固定 V4.1 Flash1017、同一次 8×H200 分配、TP8/EP8、并发 1、121 个冻结 validation 前缀、
16 instance / 15 canonical source、3659–65825 token、T=0、真实 EOS、最多输出 512 token。
三个变体各三遍；每遍 121 个请求，共 1089 个正式请求。
新旧 Hybrid 使用同一 extension 策略、bs1 实测 AV 成本表、融合 accept/I/O、6/16 行图；
lookahead 关闭，唯一实验变量是校准文件。DSPARK 为原生 5 草稿/6 行静态图。

## 全量目标负载

{table('all_validation')}

{comparison('all_validation')}

HTTP token/s 为串行请求的输出总数 / 请求 HTTP 耗时总和，含 prefill；
nsp 测量窗口的原始 wall 吞吐（另含请求间开销）逐遍保留在 analysis.json 的 passes.*.nsp_performance。
稳态解码为实际 CPU 提交 token / 对应提交间隔，丢弃每请求前 8 / 后 2 个提交轮次，
不含 prefill；其分子分母对应同一批提交轮次，不能当作 GPU kernel span。
短输出没有稳态窗口时仍保留在 HTTP 与 AL 总体。

## 校准器未见过的来源

{table('fold0_heldout')}

{comparison('fold0_heldout')}

新校准文件 fold0 训练于 11 个来源；上述四个来源没有参与该文件拟合。
完整 121 前缀包含拟合来源，只表示目标负载性能。此处沿用原 validation，未测 SWE 任务成功率。

## 三遍重复

| 比较 | 第一次解码变化 | 第二次解码变化 | 第三次解码变化 |
|---|---:|---:|---:|
"""
for population, label in (("all_validation", "全量新/旧"), ("fold0_heldout", "留出新/旧"),
                           ("all_validation", "全量新/DSPARK")):
    key = "new_over_dspark" if "DSPARK" in label else "new_over_old"
    r = data["comparisons"][population][key]["per_repeat_ratios"]
    text += "| " + label + " | " + " | ".join(change(r[str(i)]["decode_tokens_per_second"]) for i in (1, 2, 3)) + " |\n"
text += """
服务器顺序预先固定为 DSPARK1→旧1→新1→新2→DSPARK2→旧2→旧3→新3→DSPARK3；
第二遍输入反序，同一遍三个变体逐请求 seed 一致。模型启动、warmup 和图捕获不计时。

## 解码吞吐的两个因素

| 变体 | 稳态提交 token / 间隔 | 稳态提交间隔 ms | 解码 token/s |
|---|---:|---:|---:|
"""
for key, label in (("dspark", "DSPARK"), ("old", "旧校准 Hybrid AV"), ("new", "新校准 Hybrid AV")):
    row = data['populations']['all_validation'][key]
    text += (f"| {label} | {row['decode_output_tokens']/row['decode_intervals']:.4f} | "
             f"{1000*row['decode_seconds']/row['decode_intervals']:.4f} | "
             f"{row['decode_tokens_per_second']:.2f} |\n")
text += """

这两个量来自同一稳态窗口，吞吐等于左列除以中列。AL 使用完整请求，不能与稳态间隔
混在一起推算吞吐。extension 模式保留 MTP 的五个 token，contains 成立时才追加 n-gram；
新旧校准在相同前缀和草稿下只改变 survival 与 AV 预算，不改变 contains 的 token 判断。
实际输出轨迹可能不同，表中差异不能单独归因为校准精度。

## 8K 上下文分组

| 上下文 | 独立前缀 | DSPARK 解码 token/s | 旧校准 | 新校准 | 新/旧变化 | 新 AL | 新宽图占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for lower, values in sorted(data["by_context"].items(), key=lambda item: int(item[0])):
    a, b, c = (values[key] for key in ("dspark", "old", "new"))
    start = int(lower) // 1024
    text += (f"| {start}K–{start+8}K | {c['unique_prefixes']} | "
             f"{a['decode_tokens_per_second']:.2f} | {b['decode_tokens_per_second']:.2f} | "
             f"{c['decode_tokens_per_second']:.2f} | {change(c['decode_tokens_per_second']/b['decode_tokens_per_second'])} | "
             f"{c['nsp_al']:.3f} | {percent(c['wide_graph_fraction'])} |\n")
text += f"""
各请求完整 512-token 输出窗口均处于其原始 8K bin 内；没有用 prompt 长度推测跨 bin 的轮次。
8K=8192 token；64K–72K 档的原始前缀实际仅覆盖 65536–65825 token，再加已提交输出，
不能视为测过完整 72K。0K–8K 档仅有两个独立前缀，分组增益只能描述这两个样本。
新校准宽图短 cap 仍有 **{new['wide_graph_short_cap_cycles']}** 轮，占宽图 **{percent(new['wide_graph_short_cap_fraction'])}**。

## 验证与边界

所有请求经 nsp eval，实际 cap 草稿位接受率分母为 Σ(cap−1)。逐轮 CPU 观察器只读取已有
提交计数并记录 monotonic 时间；每请求结束写一次文件，无 CUDA Event 或逐请求 D2H。
native 仅启用 core,step_cpu_time，各变体使用同一观察器；原始未提交 overlap forward 单独排除。
聚类 bootstrap 固定 seed42、2000 次，以 canonical source 为抽样单元并保留它的所有前缀与重复。
区间以此 allocation 为条件，不能代替跨硬件重复；生成长度和 expert route 也可能变化。
按用户要求未做数值差分，不宣称输出无损或更高并发收益。

源码：`{data['source_commit']}`。managed UUID：`{resources['managed_uuid']}`。
全部 Job 及副本已终态，原始归档及逐文件 SHA 已核对。

平台状态：{', '.join(f"{key}={value['phase']}" for key, value in resources['jobs'].items())}。

- [完整机器分析](analysis.json)
- [资源与传输回执](resource-receipts.json)
- [预先固定的协议](../calibrated-throughput/PROTOCOL.md)
- [源码和输入指纹](preparation.json)
"""
if resources.get("postprocessing", {}).get("state") == "recovered_on_cpu":
    text += """

九遍正式评测和九次 warmup 的 nsp Run 均 succeeded。最后的 CPU 汇总脚本错误地要求
静态 DSPARK 返回 cap 直方图，导致 GPU wrapper 最终记录为 Failed。
原始回执完整；离线修复后核对静态 proposed_drafts=5×verify、每轮六行图及全部 token 计数，
重新生成本报告。冻结的模型、运行时代码、采样和测量窗口未改动，平台失败状态原样保留。
详见 [analysis-repair.json](analysis-repair.json) 及资源回执中的 postprocessing。
日志运输中一个分片被拆成 1657 与 1343 个字符并错序；重组后归档 SHA 与远端原始 SHA
一致，1715 项文件 SHA 全部通过。原始日志保留，详见
[运输恢复回执](transport-recovery/recovery-receipt.json)。
"""
(HERE / "RESULTS.md").write_text(text)
print(HERE / "RESULTS.md")
