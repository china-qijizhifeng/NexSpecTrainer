"""Freeze real target-only receipts and prepare source-disjoint nsp folds.

Run with the same Python environment used for ``nsp calibrate``. This script
does not fit a model; all fitting is submitted through nsp.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from specforge.hybrid.calibration import source_groups


ROOT = Path(__file__).resolve().parents[3]
DEST = Path(__file__).resolve().parent
DEDUP = "--deduplicate-forks" in sys.argv[1:]
if DEDUP:
    DEST = DEST / "source-dedup"
ARCHIVE = ROOT / "acceptance/hybrid-spark-v41-20261112/denovo-ctx8k-r1-artifacts"
FULL = ARCHIVE / "run/full-model"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_frozen(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"refusing to replace different frozen input: {path}")
    path.write_bytes(data)


def write_json(path, data):
    write_frozen(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def prepare():
    DEST.mkdir(parents=True, exist_ok=True)
    show_path = FULL / "target/measured-show.stdout"
    show = json.loads(show_path.read_text())
    assert show["state"] == "succeeded" and show["kind"] == "eval"
    serving = show["completion"]["stages"]["serving"]
    assert serving["complete"] and serving["runtime"]["speculative_algorithm"] is None
    request_path = FULL / "nsp/runs" / show["id"] / "attempts/0001/requests.jsonl"
    prompt_path = ARCHIVE / "control/frozen-inputs/measured-prompts.jsonl"
    input_path = prompt_path.with_name("inputs.json")
    source = json.loads(input_path.read_text())
    assert digest(prompt_path) == serving["prompts_sha256"]
    prompts = {row["id"]: row for row in map(json.loads, prompt_path.read_text().splitlines())}
    requests = list(map(json.loads, request_path.read_text().splitlines()))
    assert len(prompts) == len(requests) == serving["request_count"] == 121
    hashes = {row["name"]: row["sha256"] for row in serving["checkpoint_identity"]["files"]
              if "sha256" in row}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        assert hashes[name] == source["official_encoding"]["files"][name]
    traces = []
    for receipt in requests:
        prompt = prompts.pop(receipt["sample_id"])
        assert receipt["phase"] == "measure" and receipt["sampling"]["temperature"] == 0
        assert receipt["input_ids"] == prompt["input_ids"]
        assert receipt["output_ids"] == receipt["response"]["output_ids"]
        assert len(receipt["output_ids"]) == receipt["completion_tokens"]
        traces.append({
            "sample_id": receipt["sample_id"], "request_id": receipt["request_id"],
            "input_ids": receipt["input_ids"], "output_ids": receipt["output_ids"],
            "phase": receipt["phase"], "sampling": receipt["sampling"],
            "finish_reason": receipt["meta_info"]["finish_reason"],
            "provenance": {**prompt["provenance"], "target_run_id": show["id"],
                           "output_source": "target-only greedy serving receipt"},
        })
        if DEDUP:
            # Fork aliases with the same repository name and commit belong to
            # one conservative source group even if instance_id differs.
            parts = prompt["provenance"]["instance_id"].split("__")
            assert len(parts) == 3 and all(parts)
            traces[-1]["provenance"]["calibration_source_id"] = "__".join(parts[1:])
    assert not prompts
    trace_path = DEST / "target-traces.jsonl"
    write_frozen(trace_path, b"".join(
        (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        for row in traces))
    group_field = "provenance.calibration_source_id" if DEDUP else "provenance.instance_id"
    groups, _ = source_groups(traces, group_field)
    unique = sorted(set(groups))
    assert len(unique) == (15 if DEDUP else 16)
    remaining = set(range(len(unique)))
    folds = []
    # Select disjoint four-task partitions using task identities only. No
    # outcomes, n-gram matches, labels or fit metrics affect this selection.
    for fold in range(4):
        heldout_size = 3 if DEDUP and fold == 3 else 4
        seeds = [42] if fold == 0 else range(100_000)
        for seed in seeds:
            indices = set(torch.randperm(len(unique), generator=torch.Generator().manual_seed(seed))[:heldout_size].tolist())
            if indices <= remaining:
                break
        else:
            raise RuntimeError("could not construct the next source-disjoint fold")
        remaining -= indices
        heldout = sorted(unique[index] for index in indices)
        folds.append({"fold": fold, "seed": seed, "validation_source_groups": heldout,
                      "validation_trace_indices": [i for i, group in enumerate(groups) if group in heldout]})
        if DEDUP:
            folds[-1]["validation_fraction"] = heldout_size / len(unique)
    assert not remaining
    provenance = {
        "target": hashes["config.json"], "tokenizer": hashes["tokenizer.json"],
        "runtime": digest(FULL / "target/launch.json"), "dataset": digest(prompt_path),
        "target_checkpoint": serving["checkpoint"], "target_run_id": show["id"],
        "dataset_name": source["dataset"], "dataset_revision": source["dataset_revision"],
        "source_parquet_sha256": source["source_parquet_sha256"],
        "source_split": "validation", "runtime_version": serving["runtime"]["version"],
        "sampling": serving["sampling"],
    }
    for fold in folds:
        write_json(DEST / f"fold-{fold['fold']}.json", {
            "schema_version": 1, "traces": trace_path.name, "temperature": 0,
            "provenance": provenance, "stride": 1, "ridge": 0.001,
            "validation_fraction": fold.get("validation_fraction", 0.25), "seed": fold["seed"], "max_iter": 100,
            "group_field": group_field,
        })
    write_json(DEST / "fold-plan.json", {"split_unit": group_field, "folds": folds})
    files = [request_path, prompt_path, input_path, show_path,
             FULL / "target/measured-results.stdout", FULL / "target/launch.json",
             FULL / "reused-ngram-calibrator.json"]
    manifest = {
        "schema_version": 1, "target_run_id": show["id"],
        "files": [{"path": str(path.relative_to(ROOT)), "sha256": digest(path),
                   "bytes": path.stat().st_size} for path in files],
        "traces_sha256": digest(trace_path), "traces": len(traces),
        "source_tasks": len(unique), "source_task_prefix_counts": dict(sorted(Counter(
            row["provenance"]["instance_id"] for row in traces).items())),
        "source_split_counts": dict(Counter(row["provenance"]["split"] for row in traces)),
        "sampling_receipt_counts": dict(Counter(json.dumps(row["sampling"], sort_keys=True) for row in traces)),
        "input_tokens": {"minimum": min(len(row["input_ids"]) for row in traces),
                         "maximum": max(len(row["input_ids"]) for row in traces)},
        "output_tokens": sum(len(row["output_ids"]) for row in traces),
        "provenance": provenance,
        "limitations": ["Only 16 DeNovoSWE source tasks; no general-text or code-editing coverage.",
                        "Outputs are censored at EOS or 512 tokens; no future tokens are manufactured.",
                        "Four-fold estimates are held out by source task; deployment fold 0 fits 12 tasks.",
                        "The source dataset validation split is repurposed here for calibration; it is not an untouched final test set."],
    }
    if DEDUP:
        instances = sorted({row["provenance"]["instance_id"] for row in traces})
        canonical = {row["provenance"]["calibration_source_id"]:
                     sorted({candidate["provenance"]["instance_id"] for candidate in traces
                             if candidate["provenance"]["calibration_source_id"] == row["provenance"]["calibration_source_id"]})
                     for row in traces}
        manifest.update(source_instances=len(instances), merged_forks={key: values for key, values in canonical.items() if len(values) > 1},
                        source_group_field=group_field)
        manifest["limitations"][0] = "Only 16 DeNovoSWE instances / 15 conservative source groups; no general-text or code-editing coverage."
        manifest["limitations"][2] = "Four-fold estimates exclude all aliases of a source; deployment fold 0 fits 11 source groups."
    write_json(DEST / "input-manifest.json", manifest)
    print(json.dumps({"trace_path": str(trace_path), "traces_sha256": manifest["traces_sha256"],
                      "traces": len(traces), "tasks": len(unique),
                      "folds": [{"fold": f["fold"], "seed": f["seed"],
                                 "heldout_tasks": len(f["validation_source_groups"]),
                                 "heldout_traces": len(f["validation_trace_indices"])} for f in folds]}, indent=2))


if __name__ == "__main__":
    prepare()
