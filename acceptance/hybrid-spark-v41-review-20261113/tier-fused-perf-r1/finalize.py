"""Verify immutable receipts and compare native AV tier throughput."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "calibrated-throughput"))
from analyze_benchmark import analyze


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
    archive = read(HERE / "artifact-index.json") if (HERE / "artifact-index.json").exists() else read(HERE / "artifacts/control/artifact-index.json")
    for name, entry in archive["files"].items():
        path = HERE / "artifacts" / name
        assert path.stat().st_size == entry["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name
    stats = analyze(root)
    (HERE / "analysis.json").write_text(json.dumps(stats, indent=2) + "\n")
    pop = stats["populations"]["all_validation"]
    assert pop["new"]["wide_graph_short_cap_cycles"] == 0
    old, new = pop["old"], pop["new"]
    comparison = stats["comparisons"]["all_validation"]["new_over_old"]
    limits = comparison["source_cluster_bootstrap_95_percent"]["decode_tokens_per_second"]
    gain = (comparison["ratios"]["decode_tokens_per_second"] - 1) * 100
    lines = ["# AV 规划融合实测", "", f"解码吞吐变化 {gain:+.3f}%；来源聚类 bootstrap 95% 区间 "
        f"{(limits[0]-1)*100:+.3f}%～{(limits[1]-1)*100:+.3f}%。", "",
        "| 指标 | 融合前（已按 cap 降档） | 融合后（同样按 cap 降档） |", "| --- | ---: | ---: |"]
    for title, key, factor, digits in (("解码 token/s", "decode_tokens_per_second", 1, 3),
        ("HTTP token/s（含 prefill）", "http_tokens_per_second", 1, 3),
        ("AL", "nsp_al", 1, 4), ("cap 接受率 %", "cap_acceptance_rate", 100, 3),
        ("宽图比例 %", "wide_graph_fraction", 100, 3),
        ("宽图中 cap≤6 比例 %", "wide_graph_short_cap_fraction", 100, 3)):
        lines.append(f"| {title} | {old[key]*factor:.{digits}f} | {new[key]*factor:.{digits}f} |")
    lines += ["", "| 稳态间隔 | 融合前（已按 cap 降档） | 融合后（同样按 cap 降档） |", "| --- | ---: | ---: |",
        f"| ms/轮 | {old['decode_seconds']/old['decode_intervals']*1000:.5f} | {new['decode_seconds']/new['decode_intervals']*1000:.5f} |",
        f"| token/轮 | {old['decode_output_tokens']/old['decode_intervals']:.5f} | {new['decode_output_tokens']/new['decode_intervals']:.5f} |",
        "", "相同 8×H200、TP8/EP8、并发一、新校准和 SPS 表，两个独立 server，先融合前、后融合后，各完整跑一遍。",
        "每遍全部 121 个 DeNovoSWE validation 前缀，最多 512 输出 token、真实 EOS；两者均按同一正序输入。",
        "全部请求经过 nsp。解码按提交 token delta / CPU monotonic 间隔，丢首八/末二轮；HTTP 含 prefill 单列。",
        "没有执行数值差分；完整验证集含校准拟合来源，四个未拟合来源单列于 analysis.json。",
        "单 allocation、各一遍结果和来源聚类区间不能覆盖跨硬件漂移。", "",
        "| 重复 | 新/旧解码变化 |", "| --- | ---: |"]
    for repeat, values in comparison["per_repeat_ratios"].items():
        lines.append(f"| {repeat} | {(values['decode_tokens_per_second']-1)*100:+.3f}% |")
    lines += ["", "| 8K ctx bin 下界 | 新/旧解码变化 |", "| --- | ---: |"]
    for lower, values in stats["by_context"].items():
        ratio = values["new"]["decode_tokens_per_second"] / values["old"]["decode_tokens_per_second"]
        lines.append(f"| {int(lower)//1024}K | {(ratio-1)*100:+.3f}% |")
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
