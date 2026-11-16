"""Assemble a batch-one native SPS table from measured forced-budget cells.

M denotes the planner's requested anchor-plus-budget count, not the replayed
graph tier. Every M is measured separately; no 6-to-16 row interpolation is
used. Native SpsCostTable has no context or batch dimension, so its pooled
output is explicitly restricted to one running request and an equal-bin mix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

WIDTH = 16
WARMUP_STEPS = 8
MIN_STEADY_STEPS = 64
TAIL_STEPS = 2
MAX_STEP_MS = 1000.0
MAX_OVERLAP_TAIL_STEPS = 1


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile(values, fraction):
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lo = math.floor(offset)
    hi = math.ceil(offset)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (offset - lo)


def forced_fraction(m):
    if type(m) is not int or not 1 <= m <= WIDTH:
        raise ValueError("M must be an integer in [1,16]")
    # The endpoint forbids fraction=0. A positive fraction below 1/15 still
    # produces int(frac * 15)=0; the quarter-token slack avoids rounding down
    # at the other exact integer boundaries.
    return 1.0 if m == WIDTH else (m - 1 + 0.25) / (WIDTH - 1)


def split_request_steps(records):
    groups = []
    for record in records:
        if record.get("step_cpu_ms") is None:
            groups.append([])
        if not groups:
            raise ValueError("first decode step lacks the prefill timing reset")
        groups[-1].append(record)
    return groups


def measured_cells(payload, receipts, prompts, *, repeat, m, graph_grid=(6, 16)):
    if (payload.get("mode") != "compact" or payload.get("simulate_acc_len") != 1.0
            or payload.get("verify_num_draft_tokens") != WIDTH):
        raise ValueError("cost collection requires compact, width=16, simulated AL=1")
    if set(payload.get("components", [])) != {"core", "step_cpu_time"}:
        raise ValueError("cost collection must avoid request D2H and GPU-event probes")
    groups = split_request_steps(payload["records"])
    if len(groups) != len(receipts) or len(receipts) != len(prompts):
        raise ValueError("prefill-separated native step groups disagree with nsp requests")
    if [row["sample_id"] for row in receipts] != [row["id"] for row in prompts]:
        raise ValueError("concurrency-one nsp receipt order differs from frozen prompt order")
    expected_tier = next(tier for tier in graph_grid if tier >= m)
    cells = []
    for group, receipt, prompt in zip(groups, receipts, prompts, strict=True):
        meta = receipt["meta_info"]
        if receipt.get("sampling", {}).get("ignore_eos") is not True:
            raise ValueError("fixed-length cost requests require explicit nsp ignore_eos receipts")
        committed_cycles = meta["spec_verify_ct"]
        extra_tail = len(group) - committed_cycles
        if (meta.get("num_retractions") != 0 or not 0 <= extra_tail <= MAX_OVERLAP_TAIL_STEPS
                or receipt["completion_tokens"] != committed_cycles + 1
                or any(right["forward_ct"] != left["forward_ct"] + 1
                       for left, right in zip(group, group[1:]))):
            raise ValueError("simulated-one-token progress or request-step attribution failed")
        caps = meta.get("spec_cap_lens_histogram")
        if (not isinstance(caps, list) or sum(caps) != committed_cycles
                or any(count and (cap < 1 or cap > min(m, expected_tier))
                       for cap, count in enumerate(caps))):
            raise ValueError("native request cap histogram is missing or exceeds its planned budget")
        # The overlap loop submits at most one forward before it processes the
        # previous result. A final speculative forward can be uncommitted;
        # nsp's request verify counter defines the committed prefix. Internal
        # gaps are rejected above, so only the explicit trailing slot is cut.
        committed = group[:committed_cycles]
        steady = committed[WARMUP_STEPS:-TAIL_STEPS]
        if len(steady) < MIN_STEADY_STEPS:
            raise ValueError(f"{prompt['id']} M={m}: only {len(steady)} steady steps")
        for record in steady:
            if (record["num_running_reqs"] != 1 or record["budget"] != m - 1
                    or record["num_verify_tokens"] != expected_tier
                    or record["verify_tokens_graph_key"] != expected_tier
                    or record["verify_tokens_local"] != m):
                raise ValueError(f"requested M={m} did not hold its native budget/tier")
            ms = record.get("step_cpu_ms")
            if not isinstance(ms, (float, int)) or not math.isfinite(ms) or not 0.05 <= ms <= MAX_STEP_MS:
                raise ValueError(f"invalid steady host cadence: {ms!r} ms")
        seconds = [record["step_cpu_ms"] / 1000 for record in steady]
        cells.append(dict(repeat=repeat, sample_id=prompt["id"],
            ctx_bin_lower=prompt["provenance"]["ctx_bin"]["lower"],
            input_tokens=len(prompt["input_ids"]), num_reqs=1, requested_m=m,
            native_budget=m - 1, graph_tier=expected_tier, steady_steps=len(steady),
            discarded_initial_steps=WARMUP_STEPS, discarded_tail_steps=TAIL_STEPS,
            first_forward_ct=steady[0]["forward_ct"], last_forward_ct=steady[-1]["forward_ct"],
            median_step_seconds=statistics.median(seconds),
            p10_step_seconds=quantile(seconds, 0.1), p90_step_seconds=quantile(seconds, 0.9),
            min_step_seconds=min(seconds), max_step_seconds=max(seconds),
            request_id=receipt["request_id"], completion_tokens=receipt["completion_tokens"],
            actual_cap_rows_histogram=caps,
            actual_cap_rows_sum=sum(cap * count for cap, count in enumerate(caps)),
            actual_cap_rows_scope="entire request including discarded timing steps; per-step caps not copied to host",
            request_verify_cycles=committed_cycles, native_observed_steps=len(group),
            discarded_overlap_tail_steps=extra_tail,
            discarded_overlap_forward_cts=[row["forward_ct"] for row in group[committed_cycles:]]))
    return cells


def monotone_costs(values):
    """Equal-weight nondecreasing least-squares projection (PAVA)."""
    blocks = []
    for value in values:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("step costs must be positive finite seconds")
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    return [total / count for total, count in blocks for _ in range(count)]


def costs_for_cells(cells):
    bins = sorted({cell["ctx_bin_lower"] for cell in cells})
    by_bin = {}
    for lower in bins:
        medians = []
        for m in range(1, WIDTH + 1):
            values = [cell["median_step_seconds"] for cell in cells
                      if cell["ctx_bin_lower"] == lower and cell["requested_m"] == m]
            if not values:
                raise ValueError(f"missing measured M={m}, context bin={lower}")
            medians.append(statistics.median(values))
        by_bin[lower] = dict(raw=medians, fitted=monotone_costs(medians))
    pooled_raw = [statistics.fmean(by_bin[lower]["raw"][m] for lower in bins) for m in range(WIDTH)]
    return by_bin, dict(raw=pooled_raw, fitted=monotone_costs(pooled_raw))


def native_table(costs):
    return dict(sample_batch_tokens=list(range(1, WIDTH + 1)),
                sample_steps_per_sec=[1 / value for value in costs], max_batch_tokens=WIDTH)


def error_stats(errors):
    return dict(n=len(errors), median_relative_error=statistics.median(errors),
                p95_relative_error=quantile(errors, 0.95), max_relative_error=max(errors))


def fit(root):
    root = Path(root)
    cells_path = root / "cells.jsonl"
    cells = [json.loads(line) for line in cells_path.read_text().splitlines() if line.strip()]
    experiment = json.loads((root / "experiment.json").read_text())
    expected = {(repeat, row["id"], m) for repeat in range(experiment["repeats"])
                for row in experiment["samples"] for m in range(1, WIDTH + 1)}
    observed = [(c["repeat"], c["sample_id"], c["requested_m"]) for c in cells]
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("cost cells are duplicated or the complete frozen sweep is missing")
    for cell in cells:
        if (cell["num_reqs"] != 1 or cell["steady_steps"] < MIN_STEADY_STEPS
                or cell["native_budget"] != cell["requested_m"] - 1
                or cell["graph_tier"] != (6 if cell["requested_m"] <= 6 else 16)):
            raise ValueError("cost cell is outside the declared batch-one graph regime")
    repeats = sorted({c["repeat"] for c in cells})
    if len(repeats) < 3:
        raise ValueError("three complete repeats are required, including an independent holdout")
    training = [cell for cell in cells if cell["repeat"] != repeats[-1]]
    heldout = [cell for cell in cells if cell["repeat"] == repeats[-1]]
    train_bins, train_pool = costs_for_cells(training)
    errors = {"per_context": [], "equal_bin_pooled": []}
    for cell in heldout:
        index, actual = cell["requested_m"] - 1, cell["median_step_seconds"]
        errors["per_context"].append(abs(train_bins[cell["ctx_bin_lower"]]["fitted"][index] - actual) / actual)
        errors["equal_bin_pooled"].append(abs(train_pool["fitted"][index] - actual) / actual)
    bins, pooled = costs_for_cells(cells)
    tables = {"equal-bin-bs1.json": native_table(pooled["fitted"])}
    tables.update({f"ctx-{lower:05d}-bs1.json": native_table(values["fitted"])
                   for lower, values in bins.items()})
    for name, table in tables.items():
        write(root / "tables" / name, table)
    report = dict(schema_version=1, state="measured_costs_pending_serving_validation",
        cells=len(cells), measured_m=list(range(1, WIDTH + 1)), measured_graph_tiers=[6, 16],
        m_semantics="requested M=1+budget; graph rounds M<=6 to 6 and M>=7 to 16",
        unit="seconds per steady server host step; SPS=1/seconds",
        fitting="median across repeats within each bin/M, then nondecreasing PAVA; pooled costs are the equal-bin arithmetic mean before PAVA",
        holdout_repeat=repeats[-1], holdout={name: error_stats(values) for name, values in errors.items()},
        by_context={str(lower): value for lower, value in bins.items()}, pooled=pooled,
        scope=dict(num_running_reqs=1, tp=8, ep=8, max_m=16, context_bins=sorted(bins),
                   pooled_bin_weights={str(lower): 1 / len(bins) for lower in bins},
                   simulated_accept_length=1.0, acceptance_quality_claim=False,
                   context_aware_runtime_lookup=False, multi_request_validated=False),
        cells_sha256=sha(cells_path), experiment_sha256=sha(root / "experiment.json"),
        tables={name: sha(root / "tables" / name) for name in tables})
    write(root / "fit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = fit(args.root)
    print(json.dumps({"cells": result["cells"], "holdout": result["holdout"],
                      "state": result["state"]}))
