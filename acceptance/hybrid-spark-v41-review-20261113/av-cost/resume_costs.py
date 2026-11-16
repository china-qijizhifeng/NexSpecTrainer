"""Read-only audit and frozen reuse of the completed r3 cost sweep.

The source receipt is deliberately pinned to one measured allocation. It is
not a mechanism to accept arbitrary JSON tables or to repair incomplete data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from cost_table import measured_cells, sha, write

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]
ORIGIN = HERE / "resume-cost-origin.json"


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_files(root, expected):
    root = Path(root)
    for relative, digest in expected.items():
        path = root / relative
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"frozen cost source changed or is missing: {relative}")


def audit(root, *, origin=ORIGIN):
    """Recheck every original cell against its native and nsp raw receipts."""
    root = Path(root).resolve()
    pins = read(origin)
    verify_files(root, pins["files"])
    experiment, report = read(root / "experiment.json"), read(root / "fit.json")
    if (experiment["source_commit"] != pins["source_commit"]
            or experiment["repeats"] != 3 or experiment["output_tokens"] != 128
            or experiment["requested_m"] != list(range(1, 17))
            or experiment["expected_graph_grid"] != [6, 16]
            or experiment["concurrency"] != 1
            or report["cells"] != 432
            or report["cells_sha256"] != sha(root / "cells.jsonl")
            or report["experiment_sha256"] != sha(root / "experiment.json")):
        raise ValueError("resume source is not the pinned complete 432-cell experiment")
    rows_by_id = {row["id"]: row for row in jsonl(root / "measured-prompts.jsonl")}
    rows = [rows_by_id[row["id"]] for row in experiment["samples"]]
    rebuilt = []
    for repeat in range(3):
        order = list(range(1, 17))
        if repeat % 2:
            order.reverse()
        ordered_rows = rows[repeat:] + rows[:repeat]
        for m in order:
            phase = root / "collection" / f"r{repeat}-m{m:02d}"
            if read(phase / "result.json")["result"]["complete"] is not True:
                raise ValueError(f"incomplete nsp cost evaluation: {phase.name}")
            rebuilt.extend(measured_cells(read(phase / "native-records.json"),
                jsonl(phase / "requests.jsonl"), ordered_rows, repeat=repeat, m=m))
    cells = jsonl(root / "cells.jsonl")
    if rebuilt != cells or len(cells) != 432:
        raise ValueError("raw native/nsp receipts do not reproduce all 432 frozen cells")
    if read(root / "native-load-check.json")["table_sha256"] != pins["table_sha256"]:
        raise ValueError("source native load check used a different table")
    for name, digest in report["tables"].items():
        if pins["files"].get("tables/" + name) != digest:
            raise ValueError("source fit/table provenance differs")
    return pins, dict(state="complete_measured_sweep_audited", cells=len(cells),
        steady_steps=sum(cell["steady_steps"] for cell in cells),
        raw_requests_rechecked=432, refitted=False, resampled=False,
        source_commit=pins["source_commit"], table_sha256=pins["table_sha256"],
        origin_receipt_sha256=sha(origin), source_directory=str(root))


def freeze(root, output, args, rows):
    pins, receipt = audit(root)
    experiment = read(Path(root) / "experiment.json")
    samples = [{key: value for key, value in row.items() if key != "input_ids"} |
               {"input_tokens": len(row["input_ids"])} for row in rows]
    if (samples != experiment["samples"] or args.repeats != experiment["repeats"]
            or args.output_tokens != experiment["output_tokens"]
            or sha(args.prompts) != experiment["prompt_sha256"]
            or sha(args.calibrator) != experiment["calibrator_sha256"]
            or sha(args.prompt_manifest) != pins["files"]["inputs.json"]):
        raise ValueError("resume prompts, calibrator, samples or experiment settings differ")
    verify_files(SOURCE, pins["source_files"])
    from specforge.nsp.eval_inputs import serving_checkpoint_identity
    identity = serving_checkpoint_identity(args.model)
    if (identity["path"] != pins["model_path"]
            or identity["fingerprint"] != pins["model_fingerprint"]):
        raise ValueError("resume model config/index/shard-stat identity differs")
    receipt["model_identity_format"] = identity["format"]
    receipt["model_fingerprint"] = identity["fingerprint"]
    receipt["model_identity_scope"] = "config/index SHA256 plus weight shard size/mtime; not full shard content hashes"
    receipt["frozen_files"] = pins["files"]
    receipt["source_files"] = pins["source_files"]
    for relative, digest in pins["files"].items():
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != digest:
                raise ValueError(f"new output conflicts with frozen source: {relative}")
        else:
            shutil.copy2(Path(root) / relative, target)
    write(output / "resumed-cost-provenance.json", receipt)
    return pins, read(output / "fit.json")


def runtime_identity(private, pins, *, require_managed_image):
    verify_files(private, pins["runtime_files"])
    image = None
    run_dir = os.environ.get("RUN_DIR")
    if run_dir:
        manifest = read(Path(run_dir) / "run.json")
        image = manifest["yicloud"]["payload"]["TaskSpecs"]["t0"]["Image"]
        if image != pins["image"]:
            raise ValueError("actual AV managed allocation image differs from measured costs")
    elif require_managed_image:
        raise ValueError("actual-only requires the managed RUN_DIR image receipt")
    return dict(state="runtime_source_matches_measured_costs", image=image,
                image_check="matched" if image else "deferred_to_managed_GPU_run",
                runtime_files=pins["runtime_files"])


def compare_server_info(expected, actual):
    # Startup durations and the launch string differ between fresh processes;
    # the measured table path is intentionally replaced. Every other resolved
    # root config field, including SGLang version, must match the cost server.
    ignored = {"internal_states", "startup_time", "launch_command",
               "speculative_dspark_sps_table_path"}
    old = {key: value for key, value in expected.items() if key not in ignored}
    new = {key: value for key, value in actual.items() if key not in ignored}
    if old != new:
        changed = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
        raise ValueError(f"actual AV resolved runtime config differs from cost collection: {changed}")
    return dict(state="resolved_server_config_matches", ignored_dynamic_fields=sorted(ignored),
                compared_fields=len(old), sglang_version=actual["version"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pins, report = audit(args.root)
    verify_files(SOURCE, pins["source_files"])
    report["current_trainer_source_matches"] = True
    report["files_sha256_verified"] = len(pins["files"])
    report["source_files_sha256_verified"] = len(pins["source_files"])
    write(args.output, report)
    print(json.dumps(report))
