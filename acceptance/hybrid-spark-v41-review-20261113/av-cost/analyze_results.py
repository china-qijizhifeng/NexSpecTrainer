"""Read completed AV receipts without changing frozen GPU measurement code."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from cost_table import error_stats


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing_stats(values):
    if not values:
        return dict(n=0, median_ms=None, mean_ms=None, min_ms=None, max_ms=None)
    return dict(n=len(values), median_ms=statistics.median(values),
                mean_ms=statistics.fmean(values), min_ms=min(values), max_ms=max(values))


def request_groups(records):
    groups = []
    for record in records:
        if record.get("step_cpu_ms") is None:
            groups.append([])
        if not groups:
            raise ValueError("native stream did not start with a prefill timing reset")
        groups[-1].append(record)
    return groups


def old_source_transitions(path):
    requests = defaultdict(list)
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            if row["variant"] == "hybrid" and row["phase"] == "measured":
                requests[row["request_id"]].append(row)
    result = {}
    for lag in (1, 2):
        counts = Counter()
        for rows in requests.values():
            rows.sort(key=lambda row: int(row["cycle_id"]))
            for index, row in enumerate(rows):
                if index < lag:
                    counts["cold_steps"] += 1
                    continue
                previous = int(rows[index - lag]["candidate_length"]) > 5
                current = int(row["candidate_length"]) > 5
                counts[f"previous_{'long' if previous else 'short'}_current_{'long' if current else 'short'}"] += 1
        result[str(lag)] = dict(counts)
    return dict(source_sha256=digest(path), requests=len(requests), transitions=result,
        scope="observed candidate-length cooccurrence on old-calibrator fixed-lookahead trajectories; not actual AV decisions or counterfactual speedup")


def analyze(root, old_cycles=None):
    root = Path(root)
    summary = read(root / "summary.json")
    if summary["state"] != "completed":
        raise ValueError("AV run is incomplete")
    experiment, fit = read(root / "experiment.json"), read(root / "fit.json")
    cells = jsonl(root / "cells.jsonl")
    if fit["cells_sha256"] != digest(root / "cells.jsonl"):
        raise ValueError("fitted cells changed")
    table_dir = root / "tables"
    for name, expected in fit["tables"].items():
        if digest(table_dir / name) != expected:
            raise ValueError(f"table changed: {name}")
    cost_rows = []
    for m in range(1, 17):
        measured = [cell for cell in cells if cell["requested_m"] == m]
        cost_rows.append(dict(requested_m=m, graph_tier=6 if m <= 6 else 16,
            cells=len(measured), steady_steps=sum(cell["steady_steps"] for cell in measured),
            pooled_raw_ms=1000 * fit["pooled"]["raw"][m - 1],
            pooled_fitted_ms=1000 * fit["pooled"]["fitted"][m - 1],
            min_context_median_ms=1000 * min(cell["median_step_seconds"] for cell in measured),
            max_context_median_ms=1000 * max(cell["median_step_seconds"] for cell in measured),
            uncommitted_overlap_steps=sum(cell["discarded_overlap_tail_steps"] for cell in measured)))
    context_rows = []
    for lower, value in fit["by_context"].items():
        narrow, wide = value["fitted"][5], value["fitted"][15]
        context_rows.append(dict(ctx_bin_lower=int(lower), requested_m6_ms=1000 * narrow,
            requested_m16_ms=1000 * wide, wide_to_narrow_ratio=wide / narrow,
            added_step_ms=1000 * (wide - narrow)))
    context_rows.sort(key=lambda row: row["ctx_bin_lower"])

    phase = root / "actual-av/measured"
    receipts, payload = jsonl(phase / "requests.jsonl"), read(phase / "native-records.json")
    if payload.get("simulate_acc_len") is not None:
        raise ValueError("actual AV retained simulation")
    groups = request_groups(payload["records"])
    decode_receipts = [receipt for receipt in receipts if receipt["meta_info"]["spec_verify_ct"]]
    if len(groups) != len(decode_receipts):
        raise ValueError("actual AV request groups disagree with verify counters")
    if any(receipt["sampling"].get("ignore_eos", False) for receipt in receipts):
        raise ValueError("actual AV retained cost-only ignore_eos")
    request_rows = []
    all_graphs, all_budgets = Counter(), Counter()
    cap_counts = Counter()
    predicted = []
    committed_prediction_errors = []
    host_times = defaultdict(list)
    for receipt, group in zip(decode_receipts, groups, strict=True):
        meta, verify = receipt["meta_info"], receipt["meta_info"]["spec_verify_ct"]
        overlap = len(group) - verify
        if not 0 <= overlap <= 1:
            raise ValueError("actual AV has an unknown number of uncommitted forwards")
        committed = group[:verify]
        if any(right["forward_ct"] != left["forward_ct"] + 1 for left, right in zip(group, group[1:])):
            raise ValueError("actual AV native records contain an internal gap")
        if meta.get("num_retractions") != 0:
            raise ValueError("actual AV request was retracted")
        for step in committed:
            budget = step.get("budget")
            tier = step["num_verify_tokens"]
            if (step["num_running_reqs"] != 1 or step["verify_tokens_graph_key"] != tier
                    or (budget is not None and (step["verify_tokens_local"] != budget + 1
                        or tier != (6 if budget + 1 <= 6 else 16)))):
                raise ValueError("actual AV budget/local M/replay graph attribution differs")
        hist = meta["spec_cap_lens_histogram"]
        if sum(hist) != verify:
            raise ValueError("actual cap histogram and verify counters differ")
        graphs = Counter(row["num_verify_tokens"] for row in committed)
        budgets = Counter("unavailable" if row.get("budget") is None else str(row["budget"]) for row in committed)
        if set(graphs) - {6, 16}:
            raise ValueError("actual AV replayed an unexpected graph tier")
        long_caps = sum(hist[7:])
        wide_short = graphs[16] - long_caps
        if wide_short < 0:
            raise ValueError("long cap count exceeds wide graph count")
        proposed = sum((cap - 1) * count for cap, count in enumerate(hist))
        accepted = meta["spec_num_correct_drafts"]
        by_graph_times = defaultdict(list)
        for previous, current in zip(committed[8:-3], committed[9:-2]):
            ms = current.get("step_cpu_ms")
            if (ms is not None and previous.get("budget") == current.get("budget")
                    and previous.get("num_verify_tokens") == current.get("num_verify_tokens")):
                by_graph_times[current["num_verify_tokens"]].append(ms)
                host_times[current["num_verify_tokens"]].append(ms)
                prediction = current.get("predicted_step_ms")
                if prediction is not None:
                    committed_prediction_errors.append(abs(prediction - ms) / ms)
        request_rows.append(dict(request_id=receipt["request_id"], sample_id=receipt["sample_id"],
            ctx_bin_lower=receipt["provenance"]["ctx_bin"]["lower"],
            input_tokens=len(receipt["input_ids"]), completion_tokens=receipt["completion_tokens"],
            verify_cycles=verify, accepted_drafts=accepted, actual_draft_slots=proposed,
            nsp_al=receipt["completion_tokens"] / verify,
            cap_acceptance_rate=accepted / proposed if proposed else None,
            native_reported_draft_slots=meta["spec_num_proposed_drafts"],
            native_reported_acceptance_rate=meta["spec_accept_rate"],
            narrow_graph_cycles=graphs[6], wide_graph_cycles=graphs[16],
            wide_graph_short_cap_cycles=wide_short, cap_gt6_cycles=long_caps,
            cap_histogram=hist, budgets=dict(budgets), uncommitted_overlap_steps=overlap,
            native_observed_steps=len(group), duration_seconds=receipt["duration_seconds"],
            stable_budget_host_cadence_by_graph={str(graph): timing_stats(values)
                                                for graph, values in by_graph_times.items()}))
        all_graphs.update(graphs)
        all_budgets.update(budgets)
        cap_counts.update({cap: count for cap, count in enumerate(hist)})
        predicted.extend(row for row in committed if row.get("predicted_step_ms") is not None)
    verified_outputs = sum(row["completion_tokens"] for row in decode_receipts)
    all_verifies = sum(row["verify_cycles"] for row in request_rows)
    accepted = sum(row["accepted_drafts"] for row in request_rows)
    slots = sum(row["actual_draft_slots"] for row in request_rows)
    reported_slots = sum(row["native_reported_draft_slots"] for row in request_rows)
    long_caps = sum(count for cap, count in cap_counts.items() if cap > 6)
    totals = dict(requests=len(receipts), verified_requests=len(decode_receipts),
        prefill_only_requests=len(receipts) - len(decode_receipts), verify_cycles=all_verifies,
        all_output_tokens=sum(row["completion_tokens"] for row in receipts),
        accepted_drafts=accepted, actual_draft_slots=slots,
        nsp_al=verified_outputs / all_verifies, cap_acceptance_rate=accepted / slots if slots else None,
        native_reported_draft_slots=reported_slots,
        native_reported_acceptance_rate=accepted / reported_slots if reported_slots else None,
        acceptance_denominators="cap acceptance uses sum(cap-1); native reported rate includes width16's 15 draft slots each cycle",
        narrow_graph_cycles=all_graphs[6], wide_graph_cycles=all_graphs[16],
        wide_graph_fraction=all_graphs[16] / all_verifies,
        cap_gt6_cycles=long_caps, wide_graph_short_cap_cycles=all_graphs[16] - long_caps,
        wide_graph_short_cap_fraction=(all_graphs[16] - long_caps) / all_graphs[16] if all_graphs[16] else None,
        cap_histogram=dict(sorted(cap_counts.items())), budgets=dict(sorted(all_budgets.items())),
        no_prediction_cycles=all_verifies - len(predicted),
        uncommitted_overlap_steps=sum(row["uncommitted_overlap_steps"] for row in request_rows),
        source_attribution="missing: per-step request D2H intentionally disabled")
    totals["stable_budget_host_cadence_by_graph"] = {
        str(graph): timing_stats(values) for graph, values in host_times.items()}
    totals["prediction_error_vs_committed_host_cadence"] = (
        error_stats(committed_prediction_errors) if committed_prediction_errors else None)
    totals["prediction_error_window"] = "committed request steps only; first8/last2 excluded; adjacent equal budget and graph"
    updates = jsonl(root / "control-updates.jsonl")
    actual_update_path = root / "actual-av/control-updates.jsonl"
    actual_updates = jsonl(actual_update_path) if actual_update_path.exists() else []
    if actual_updates and any("dspark_force_budget_frac" in row["requested"] for row in actual_updates):
        raise ValueError("actual phase sent a forbidden force-fraction command")
    if any(not row["native_updated"] or any(value is not True for value in row["native_updated"]) for row in updates):
        raise ValueError("a persisted control ACK is invalid")
    output = dict(state="analyzed_completed_run", source_commit=experiment["source_commit"],
        actual_source_commit=summary.get("actual_source_commit", experiment["source_commit"]),
        costs_reused=summary.get("costs_reused", False),
        calibrator_sha256=experiment["calibrator_sha256"],
        cost=dict(cells=len(cells), repeats=experiment["repeats"],
            context_samples=experiment["samples"],
            source_instances=len({row["provenance"]["instance_id"] for row in experiment["samples"]}),
            steady_steps=sum(row["steady_steps"] for row in cells),
            uncommitted_overlap_steps=sum(row["discarded_overlap_tail_steps"] for row in cells),
            by_m=cost_rows, by_context=context_rows, holdout=fit["holdout"],
            tables=fit["tables"], scope=fit["scope"],
            max_pava_adjustment_ms=max(abs(raw - fitted) * 1000 for raw, fitted in zip(
                fit["pooled"]["raw"], fit["pooled"]["fitted"], strict=True))),
        actual_av=dict(totals=totals, requests=request_rows,
                       validation=read(root / "actual-av-validation.json")),
        native_loader=read(root / "native-load-check.json"), control_updates=len(updates),
        actual_control_updates=actual_updates,
        fingerprints={name: digest(root / name) for name in
            ("experiment.json", "fit.json", "cells.jsonl", "summary.json", "control-updates.jsonl")},
        scope="batch-one actual AV integration and measured cost model; no same-allocation baseline speedup, source counterfactual or numerical differential")
    if (root / "resumed-cost-provenance.json").exists():
        output["cost_reuse_provenance"] = read(root / "resumed-cost-provenance.json")
        output["actual_native_loader"] = read(root / "actual-native-load-check.json")
        output["actual_runtime_config_check"] = read(root / "actual-av/runtime-config-check.json")
        output["actual_fresh_adaptive_startup"] = read(root / "actual-av/adaptive-startup.json")
    if old_cycles:
        output["old_fixed_lookahead_source_transitions"] = old_source_transitions(old_cycles)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-cycles", type=Path)
    args = parser.parse_args()
    result = analyze(args.root, args.old_cycles)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(state=result["state"], cost_cells=result["cost"]["cells"],
        actual_av=result["actual_av"]["totals"])))
