"""Verify immutable receipts and compare native AV tier throughput."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibrated-throughput"))
from analyze_benchmark import analyze, request_groups


def read(path):
    return json.loads(path.read_text())


def main():
    root = HERE / "artifacts/run/full-model"
    preparation = read(HERE / "preparation.json")
    native = read(HERE / "artifacts/run/run.json")
    experiment = read(root / "experiment.json")
    assert native["source"]["commit"] == experiment["source_commit"] == preparation["source_commit"]
    assert native["yicloud"]["terminal_reconciled_at"]
    assert native["yicloud"]["terminal_phase"] == "Succeeded"
    gates = [read(root / 'lookahead-gate' / f'rank-{rank}.json') for rank in range(8)]
    assert all(gate['passed'] and len(gate['cases']) == 18 for gate in gates)
    traces = {}
    for label in ('new-1', 'new-2'):
        ranks = [[json.loads(line) for line in (root / label /
            f'probe-trace-rank-{rank}.jsonl').read_text().splitlines()] for rank in range(8)]
        assert all(sum(row['event'] == 'restored-before-measurement' for row in rows) == 1 for rows in ranks)
        graphs = [{row['cycle']: (row['rows'], row['status']) for row in rows if row['event'] == 'graph'}
            for rows in ranks]
        proposals = [{row['cycle']: (tuple(row['key']), tuple(row['hint']), row['cached'])
            for row in rows if row['event'] == 'proposal'} for rows in ranks]
        assert all(graph == graphs[0] for graph in graphs), (label, 'TP graph choices differ')
        assert all(proposal == proposals[0] for proposal in proposals), (label, 'TP cache paths differ')
        traces[label] = dict(ranks=8, cycles=len(graphs[0]), graph_choices_equal=True,
            proposal_paths_equal=True, trace_removed_before_measurement=True)
    (HERE / 'probe-validation.json').write_text(json.dumps(traces, indent=2)+'\n')
    archive = read(HERE / "artifact-index.json") if (HERE / "artifact-index.json").exists() else read(HERE / "artifacts/control/artifact-index.json")
    for name, entry in archive["files"].items():
        path = HERE / "artifacts" / name
        assert path.stat().st_size == entry["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name
    stats = analyze(root)
    (HERE / "analysis.json").write_text(json.dumps(stats, indent=2) + "\n")
    pop = stats["populations"]["all_validation"]
    old, new = pop["old"], pop["new"]
    comparison = stats["comparisons"]["all_validation"]["new_over_old"]
    limits = comparison["source_cluster_bootstrap_95_percent"]["decode_tokens_per_second"]
    gain = (comparison["ratios"]["decode_tokens_per_second"] - 1) * 100
    lines = ["# 无阻塞 lookahead 实测", "", f"解码吞吐变化 {gain:+.3f}%；来源聚类 bootstrap 95% 区间 "
        f"{(limits[0]-1)*100:+.3f}%～{(limits[1]-1)*100:+.3f}%。", "",
        "| 指标 | 精确 cap 同步降档 | 无阻塞 lookahead |", "| --- | ---: | ---: |"]
    for title, key, factor, digits in (("解码 token/s", "decode_tokens_per_second", 1, 3),
        ("HTTP token/s（含 prefill）", "http_tokens_per_second", 1, 3),
        ("AL", "nsp_al", 1, 4), ("cap 接受率 %", "cap_acceptance_rate", 100, 3),
        ("宽图比例 %", "wide_graph_fraction", 100, 3),
        ("宽图中 cap≤6 比例 %", "wide_graph_short_cap_fraction", 100, 3)):
        lines.append(f"| {title} | {old[key]*factor:.{digits}f} | {new[key]*factor:.{digits}f} |")
    lines += ["", f"原生 no-history 提交轮次：旧版 {old['av_no_history_cycles']}，新版 {new['av_no_history_cycles']}；"
        "这些轮次的 token 与时间保留在测量中，成本预测按原生缺失处理。"]
    lines += ["", "| 稳态间隔 | 精确 cap 同步降档 | 无阻塞 lookahead |", "| --- | ---: | ---: |",
        f"| ms/轮 | {old['decode_seconds']/old['decode_intervals']*1000:.5f} | {new['decode_seconds']/new['decode_intervals']*1000:.5f} |",
        f"| token/轮 | {old['decode_output_tokens']/old['decode_intervals']:.5f} | {new['decode_output_tokens']/new['decode_intervals']:.5f} |",
        "", "相同 8×H200、TP8/EP8、并发一、新校准和 SPS 表；精确同步 cap 降档与无阻塞 lookahead 按 new/old/old/new 各跑两遍。",
        "每遍全部 121 个冻结 DeNovoSWE validation 前缀，最多 512 输出 token、真实 EOS，第二遍输入反序。",
        "全部请求经过 nsp。解码为提交 token delta / CPU monotonic 间隔，丢首八/末二轮；HTTP 含 prefill 单列。",
        "主 rank 只查询 event，提示搭载已有 request header；各 TP rank 使用同一决策，未就绪保留原生档位。",
        "正式性能观测无额外 CUDA events、候选/REQS D2H；新增提示状态与 AV 快照均为 CPU 元数据，原生 budget/price 使用 source confidence。",
        "source confidence 的读取时机早于旧路径；未就绪时统一走 no-history。AV 公式保留，但新旧每轮动态 budget 不保证相同。",
        "8 卡模块验收每 rank 18 项通过；覆盖 8K/64K committed prefix/cache、不同 rank 的 D2H 完成时间、ring 满、原生 AV confidence 分歧和共享内存扩展头。",
        "每遍测量前另跑一个最多 512-token probe；新组八个 rank 的缓存路径和图宽一致，逐轮诊断已在正式测量前移除。",
        "没有执行模型输出数值差分；完整验证集含校准拟合来源，四个未拟合来源单列于 analysis.json。",
        "单 allocation、来源聚类区间不能覆盖跨硬件漂移。", "",
        "| 重复 | 新/旧解码变化 |", "| --- | ---: |"]
    for repeat, values in comparison["per_repeat_ratios"].items():
        lines.append(f"| {repeat} | {(values['decode_tokens_per_second']-1)*100:+.3f}% |")
    heldout = stats["populations"]["fold0_heldout"]
    heldout_comparison = stats["comparisons"]["fold0_heldout"]["new_over_old"]
    heldout_limits = heldout_comparison["source_cluster_bootstrap_95_percent"]["decode_tokens_per_second"]
    lines += ["", f"四个未拟合来源、{heldout['new']['unique_prefixes']} 个前缀，各变体 {heldout['new']['requests']} 个请求："
        f"解码 {heldout['old']['decode_tokens_per_second']:.3f}→{heldout['new']['decode_tokens_per_second']:.3f} token/s，"
        f"变化 {(heldout_comparison['ratios']['decode_tokens_per_second']-1)*100:+.3f}%，"
        f"来源聚类 95% 区间 {(heldout_limits[0]-1)*100:+.3f}%～{(heldout_limits[1]-1)*100:+.3f}%。",
        "", "| 8K ctx bin 下界 | 前缀数 | 旧解码 token/s | 新解码 token/s | 新/旧变化 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for lower, values in stats["by_context"].items():
        ratio = values["new"]["decode_tokens_per_second"] / values["old"]["decode_tokens_per_second"]
        lines.append(f"| {int(lower)//1024}K | {values['new']['unique_prefixes']} | "
            f"{values['old']['decode_tokens_per_second']:.3f} | {values['new']['decode_tokens_per_second']:.3f} | {(ratio-1)*100:+.3f}% |")
    from collections import Counter
    statuses = {}
    committed_statuses = {}
    for label in experiment["server_order"]:
        payload = read(root / label / "measured/native-records.json")
        requests = [row for row in stats['requests'] if row['label'] == label and row['verify_cycles']]
        committed = []
        for rows, receipt in zip(request_groups(payload['records']), requests, strict=True):
            committed.extend(rows[:receipt['verify_cycles']])
        assert len(committed) == sum(row['verify_cycles'] for row in requests)
        counts = Counter(row.get('hybrid_lookahead_status') or 'disabled' for row in committed)
        committed_statuses[label] = dict(cycles=len(committed), statuses=dict(counts),
            ready_short_downgrades=sum(row.get('hybrid_lookahead_status') == 'short'
                and row.get('verify_tokens_local', 0) > 6 and row['verify_tokens_graph_key'] == 6 for row in committed))
        statuses[label] = dict(Counter(row.get("hybrid_lookahead_status") or "disabled"
                                     for row in payload["records"]))
        for row in payload["records"]:
            if row.get("hybrid_lookahead_status") == "short":
                assert row["verify_tokens_graph_key"] == 6, row
        graph_status = Counter((row.get("hybrid_lookahead_status") or "disabled", row["verify_tokens_graph_key"])
                               for row in payload["records"])
        lines += ["", f"{label} 提示状态与图宽："]
        lines += [f"- {state} / {width} 行：{count}" for (state, width), count in sorted(graph_status.items())]

    (HERE / "lookahead-status.json").write_text(json.dumps(statuses, indent=2)+"\n")
    (HERE / "lookahead-effectiveness.json").write_text(json.dumps(committed_statuses, indent=2)+'\n')
    active = [value for key, value in committed_statuses.items() if key.startswith('new-')]
    cold = sum(value['statuses'].get('cold', 0) for value in active)
    ready = sum(value['statuses'].get('short', 0) + value['statuses'].get('long', 0) for value in active)
    unready = sum(value['statuses'].get('unready', 0) for value in active)
    downgraded = sum(value['ready_short_downgrades'] for value in active)
    lines += ["", f"排除 overlap 尾轮后，新版共 {new['verify_cycles']} 个提交轮次：cold {cold}，"
        f"ready {ready}，unready {unready}。非冷轮次的提示就绪率 {ready/(ready+unready)*100:.3f}%，"
        f"实际凭短提示从 16 行降为 6 行仅 {downgraded} 轮。见 lookahead-effectiveness.json。"]
    lines += ["", "提示状态计数包含每请求至多一个未提交的 overlap 尾轮；见 lookahead-status.json。"]
    for label, counts in statuses.items():
        lines.append(f"- {label}: {counts}")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    identity = read(HERE / "identities.json")
    jobs = {}
    for kind, job in identity["jobs"].items():
        parent = read(HERE / (kind + "-final-GetJob.json"))["Data"]
        replicas = read(HERE / (kind + "-final-ListJobReplicas.json"))["Data"]["Items"]
        assert parent["JobId"] == job and parent["Phase"] in {"Succeeded", "Failed", "Stopped"}
        assert len(replicas) == 1 and replicas[0]["Phase"] in {"Succeeded", "Failed", "Stopped"}
        jobs[kind] = dict(job_id=job, phase=parent["Phase"], replica_phases=[r["Phase"] for r in replicas])
    (HERE / "resource-receipts.json").write_text(json.dumps(dict(
        verified_at=datetime.now(timezone.utc).isoformat(), source_commit=experiment["source_commit"],
        managed_uuid=native["uuid"], run_dir=preparation["run_dir"], jobs=jobs, all_terminal=True,
        managed_terminal_reconciled_at=native["yicloud"]["terminal_reconciled_at"],
        measurement_state="completed", archive_files_verified=len(archive["files"])), indent=2) + "\n")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
