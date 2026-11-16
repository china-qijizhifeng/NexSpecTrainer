"""Evaluate frozen nsp fits on exactly one held-out fold per source task.

This script only scores coefficients; it never fits or updates them.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from specforge.hybrid.config import HybridConfig
from specforge.hybrid.replay import replay_chains


DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[2]
DEDUP = "--deduplicate-forks" in sys.argv[1:]
if DEDUP:
    DEST = DEST / "source-dedup"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def weights(artifact):
    coeff = artifact["coefficients"]
    return np.asarray(coeff["intercepts"] + coeff["match"] + [coeff["agreement"]]
                      + coeff["full"] + coeff["copy"], dtype=np.float64)


class Scores:
    def __init__(self):
        self.labels = self.accepted_labels = self.chains = self.rejected = 0
        self.log_loss = self.brier = self.first = self.observed_first = 0.0
        self.horizon = self.expected = self.accepted = 0.0
        self.s5_count = self.s5 = self.observed_s5 = 0.0

    def add(self, features, labels, coeff):
        logits = features @ coeff
        probs = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
        survival = probs.cumprod()
        n = len(labels)
        accepted = int(labels.sum())
        self.labels += n
        self.accepted_labels += accepted
        self.log_loss += float(np.sum(np.logaddexp(0, logits[:n]) - labels * logits[:n]))
        self.brier += float(np.sum((probs[:n] - labels) ** 2))
        self.chains += 1
        self.rejected += int(accepted < len(features))
        self.first += float(probs[0])
        self.observed_first += int(accepted > 0)
        self.horizon += len(features)
        self.expected += float(survival.sum())
        self.accepted += accepted
        if len(features) >= 5:
            self.s5_count += 1
            self.s5 += float(survival[4])
            self.observed_s5 += int(accepted >= 5)

    def result(self):
        assert self.labels and self.chains
        return {
            "chains": self.chains, "chains_with_rejection": self.rejected,
            "conditional_labels": self.labels, "conditional_accepted": self.accepted_labels,
            "log_loss": self.log_loss / self.labels, "brier": self.brier / self.labels,
            "mean_observed_horizon": self.horizon / self.chains,
            "predicted_first": self.first / self.chains,
            "observed_first": self.observed_first / self.chains,
            "s5_chains": int(self.s5_count),
            "predicted_s5": self.s5 / self.s5_count if self.s5_count else None,
            "observed_s5": self.observed_s5 / self.s5_count if self.s5_count else None,
            "predicted_expected_accept": self.expected / self.chains,
            "observed_mean_accept": self.accepted / self.chains,
        }


def main():
    manifest = read(DEST / "input-manifest.json")
    limitations = [f"仅覆盖 16 个 DeNovoSWE instance / {manifest['source_tasks']} 个校准来源，尚未覆盖通用文本或代码编辑负载。",
                   "输出在 EOS 或 512 token 处截断，未补造未来 token。",
                   f"四折按校准来源留出；部署候选 fold 0 仅用 {manifest['source_tasks'] - 4} 个来源拟合。",
                   "原数据集的 validation split 在本次用于校准，不能再称作独立最终测试集。",
                   "MTP confidence 的 STS 逐位置温度校准未在本任务中执行。"]
    trace_path = DEST / "target-traces.jsonl"
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == manifest["traces_sha256"]
    traces = list(map(json.loads, trace_path.read_text().splitlines()))
    plan = read(DEST / "fold-plan.json")
    old_info = next(row for row in manifest["files"] if row["path"].endswith("reused-ngram-calibrator.json"))
    old_path = ROOT / old_info["path"]
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == old_info["sha256"]
    old_weights = weights(read(old_path))
    sample_fold, fitted, runs = {}, {}, []
    for fold in plan["folds"]:
        number = fold["fold"]
        submission = read(DEST / f"fold-{number}-submission.json")
        run = submission["id"]
        attempt = DEST / "nsp/runs" / run / "attempts/0001"
        status, artifact = read(attempt / "status.json"), read(attempt / "ngram-calibrator.json")
        assert status["state"] == "succeeded"
        assert artifact["fit"]["validation_source_groups"] == fold["validation_source_groups"]
        assert artifact["fit"]["validation_trace_indices"] == fold["validation_trace_indices"]
        assert artifact["provenance"]["traces_sha256"] == manifest["traces_sha256"]
        code_hashes = {name: hashlib.sha256((attempt / "source/specforge/hybrid" / name).read_bytes()).hexdigest()
                       for name in ("calibration.py", "replay.py")}
        assert code_hashes == {name: hashlib.sha256((ROOT / "specforge/hybrid" / name).read_bytes()).hexdigest()
                               for name in code_hashes}
        fitted[number] = weights(artifact)
        assert np.isfinite(fitted[number]).all()
        for sample in fold["validation_trace_indices"]:
            assert sample not in sample_fold
            sample_fold[sample] = number
        runs.append({"fold": number, "seed": fold["seed"], "run_id": run, "attempt": 1,
                     "state": status["state"], "nsp_root": str(DEST / "nsp"),
                     "artifact": str((attempt / "ngram-calibrator.json").relative_to(ROOT)),
                     "artifact_sha256": hashlib.sha256((attempt / "ngram-calibrator.json").read_bytes()).hexdigest(),
                     "source_snapshot": read(attempt / "manifest.json"), "fit_code_sha256": code_hashes,
                     "validation_source_groups": fold["validation_source_groups"],
                     "fit": artifact["fit"]})
    assert set(sample_fold) == set(range(len(traces)))
    # The seed-42 fit stays a separately held-out deployment candidate. Copy
    # it verbatim; do not silently refit on the validation sources.
    deployment = ROOT / runs[0]["artifact"]
    (DEST / "ngram-calibrator.json").write_bytes(deployment.read_bytes())
    HybridConfig(calibrator=str(DEST / "ngram-calibrator.json")).coefficients()
    scores = {name: {"all": Scores()} for name in ("old", "new")}
    matches = Counter()
    negative_by_match = Counter()
    for sample, emitted, match, features, labels in replay_chains(traces):
        group = str(match) if match <= 7 or match == 15 else "8-9" if match < 10 else "10-14"
        ctx = (len(traces[sample]["input_ids"]) + emitted) // 8192
        fold = sample_fold[sample]
        keys = ("all", f"match:{group}", f"ctx:{ctx}", f"fold:{fold}",
                "source:" + traces[sample]["provenance"]["instance_id"])
        matches[match] += 1
        negative_by_match[match] += int(labels[-1] == 0)
        for name, coeff in (("old", old_weights), ("new", fitted[fold])):
            for key in keys:
                scores[name].setdefault(key, Scores()).add(features, labels, coeff)
    result = {name: {key: value.result() for key, value in table.items()} for name, table in scores.items()}
    # Cross-check every fold's held-out conditional losses against its durable
    # nsp result. This catches trace/split/horizon drift in report generation.
    for run in runs:
        actual = result["new"][f"fold:{run['fold']}"]
        expected = run["fit"]["validation"]
        assert actual["conditional_labels"] == expected["labels"]
        assert abs(actual["log_loss"] - expected["log_loss"]) < 1e-10
        assert abs(actual["brier"] - expected["brier"]) < 1e-10
    report = {
        "schema_version": 1, "definition": "Source-task-held-out n-gram replay; accepted drafts exclude anchor/bonus.",
        "traces_sha256": manifest["traces_sha256"], "traces": len(traces), "source_tasks": manifest["source_tasks"],
        "source_instances": manifest.get("source_instances", manifest["source_tasks"]),
        "source_group_field": plan["split_unit"], "merged_forks": manifest.get("merged_forks", {}),
        "evaluation": "Each source task is scored by the nsp fit that excluded all of its context prefixes.",
        "deployment_artifact": {"path": str((DEST / "ngram-calibrator.json").relative_to(ROOT)),
                                "sha256": runs[0]["artifact_sha256"], "source_fold": 0,
                                "training_tasks": manifest["source_tasks"] - 4, "heldout_tasks": 4},
        "audit": {"candidate_anchors": sum(len(row["output_ids"]) - 1 for row in traces),
                  "matched_anchors": sum(matches.values()), "chains_by_exact_match": dict(sorted(matches.items())),
                  "negative_chains_by_exact_match": dict(sorted(negative_by_match.items())),
                  "distinct_label_structures": runs[0]["fit"]["data_audit"]["distinct_label_structures"]},
        "scores": result, "runs": runs, "limitations": limitations,
    }
    write(DEST / "comparison.json", report)
    lines = [
        "# DeNovoSWE 真实轨迹校准", "",
        f"冻结 121 条原生 target-only、T=0 回执（16 个 instance / {manifest['source_tasks']} 个校准来源），按 `{plan['split_unit']}` 做四折。"
        "同一任务的所有上下文前缀始终在同一折；每个任务的报告分数来自未见过该任务的模型。"
        "四次拟合都通过 `nsp calibrate`，固定 stride=1、ridge=0.001、max_iter=100，没有按留出分数选超参。", "",
        "下表是逐锚点重放的 n-gram 草稿接受数，**不含 anchor/bonus，不是 serving AL 或吞吐**。"
        "链首错误之后不生成条件标签；预测和观测用同一 EOS/512-token 截断 horizon。", "",
        "| 口径 | 条件标签 | Log loss | Brier | 链首预测 / 实际 | S5 预测 / 实际 | 期望接受预测 / 实际 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if DEDUP:
        lines[3:3] = ["", "合并 `mattupstate__flask-principal__f46b75e42d9f` 与 "
                      "`pallets-eco__flask-principal__f46b75e42d9f`：这两个 fork 的仓库名和 commit 相同，"
                      "作为同一个来源划分；全部别名始终同折。"
                      "上一级目录的 instance-id 分折保留作初版审计，最终结论以本目录的保守分组为准。"]
    elif (DEST / "source-dedup").is_dir():
        lines[2:2] = ["> 本目录为初版 instance-id 分折，存在同一仓库/commit 的 fork 别名跨折。"
                      "最终结果与部署候选见 [source-dedup/README.md](source-dedup/README.md)。", ""]
    for name, label in (("old", "旧合成校准器"), ("new", "真实任务四折留出")):
        row = result[name]["all"]
        lines.append(f"| {label} | {row['conditional_labels']} | {row['log_loss']:.4f} | {row['brier']:.4f} | "
                     f"{row['predicted_first']:.3f} / {row['observed_first']:.3f} | "
                     f"{row['predicted_s5']:.3f} / {row['observed_s5']:.3f} | "
                     f"{row['predicted_expected_accept']:.3f} / {row['observed_mean_accept']:.3f} |")
    lines += ["", "| 匹配长度 | 链数 | 拒绝链数 | S5 链数 | 旧 S5 | 新 S5 | 实际 S5 | 旧期望接受 | 新期望接受 | 实际接受 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("5", "6", "7", "8-9", "10-14", "15"):
        new, old = result["new"]["match:" + key], result["old"]["match:" + key]
        lines.append(f"| {key} | {new['chains']} | {new['chains_with_rejection']} | {new['s5_chains']} | "
                     f"{old['predicted_s5']:.3f} | {new['predicted_s5']:.3f} | {new['observed_s5']:.3f} | "
                     f"{old['predicted_expected_accept']:.3f} | {new['predicted_expected_accept']:.3f} | {new['observed_mean_accept']:.3f} |")
    lines += ["", "`comparison.json` 同时保存 8K 动态可见上下文 bin、逐源任务及逐折分数，所有分母可复算。", "",
              "| 可见上下文 | 链数 | 新 S5 / 实际 | 旧期望接受 | 新期望接受 | 实际接受 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for ctx in range(9):
        new, old = result["new"][f"ctx:{ctx}"], result["old"][f"ctx:{ctx}"]
        lines.append(f"| {ctx * 8}K–{(ctx + 1) * 8}K | {new['chains']} | "
                     f"{new['predicted_s5']:.3f} / {new['observed_s5']:.3f} | "
                     f"{old['predicted_expected_accept']:.3f} | {new['predicted_expected_accept']:.3f} | {new['observed_mean_accept']:.3f} |")
    lines += ["", "这里按每个锚点的真实可见长度 `len(prompt) + emitted` 分 bin；8K=8192。"
              "64K–72K 档只覆盖到原始最长前缀 65,825 token 再加已提交输出，不能理解成覆盖完整 72K。", "",
              f"可供 V4.1 Runtime 读取的候选为 `ngram-calibrator.json`（fold 0，{manifest['source_tasks'] - 4} 个训练来源、4 个留出来源），"
              f"SHA256 `{runs[0]['artifact_sha256']}`。其余三折仅用于报告，不把四折的验证预测当作单个部署模型。", "",
              "| Fold | Seed | Run | 状态 | 留出前缀 | Log loss | 预测期望接受 / 实际 |",
              "| ---: | ---: | --- | --- | ---: | ---: | ---: |"]
    for run, fold in zip(runs, plan["folds"]):
        row = result["new"][f"fold:{run['fold']}"]
        lines.append(f"| {run['fold']} | {run['seed']} | `{run['run_id']}` | {run['state']} | "
                     f"{len(fold['validation_trace_indices'])} | {row['log_loss']:.4f} | "
                     f"{row['predicted_expected_accept']:.3f} / {row['observed_mean_accept']:.3f} |")
    fold0_long = runs[0]["fit"]["validation"]["reliability"]["15"]
    lines += ["", "总体四折分数不能替代某个部署模型的独立验证。fold 0 的长匹配留出分组仍有偏差："
              f"n=15 的 S5 预测 {fold0_long['predicted_s5']:.3f}、实际 {fold0_long['observed_s5']:.3f}；"
              f"期望接受预测 {fold0_long['predicted_expected_accept']:.3f}、实际 {fold0_long['observed_mean_accept']:.3f}。"
              "这部分需要更多独立任务，不能据本次总体均值宣称泛化问题结案。", "",
              "边界：", ""] + ["- " + note for note in limitations]
    lines += ["", "复算入口为上一级目录的 `prepare_data.py`、`submit_folds.py`、`analyze_calibration.py`，"
              + ("三个入口都加 `--deduplicate-forks`，" if DEDUP else "") + "从仓库根目录按此顺序运行。"
              "数据准备和评分需要 `PYTHONPATH=.`；提交脚本只调用标准 nsp 的 plan/submit/watch/show/results/logs。"
              "Python 依赖见 `environment.json`，须使用持久虚拟环境。初次 `uv run` 的临时解释器被清理导致 worker 未启动，"
              "失败 Run `ca_46047b22a9f1451498bb35fe` 及其回执仍保留"
              + ("在上一级 `nsp/` 中" if DEDUP else "") + "，不计为已完成的拟合。", ""]
    (DEST / "README.md").write_text("\n".join(lines))
    print(json.dumps({"deployment": report["deployment_artifact"], "old": result["old"]["all"],
                      "new": result["new"]["all"], "audit": report["audit"]}, indent=2))


if __name__ == "__main__":
    main()
