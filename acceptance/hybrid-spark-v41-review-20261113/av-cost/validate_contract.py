"""CPU contract checks using synthetic timings, never performance evidence."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import tempfile

from cost_table import fit, forced_fraction, measured_cells, write


def fixture(m):
    prompt = dict(id="fixture", input_ids=[1] * 16,
                  provenance=dict(ctx_bin=dict(lower=0, upper=8192)))
    cap = min(m, 6)
    histogram = [0] * 17
    histogram[cap] = 127
    receipt = dict(sample_id="fixture", request_id="synthetic", completion_tokens=128,
        sampling=dict(ignore_eos=True),
        meta_info=dict(num_retractions=0, spec_verify_ct=127, spec_cap_lens_histogram=histogram))
    tier = 6 if m <= 6 else 16
    records = [dict(forward_ct=index, num_running_reqs=1, budget=m - 1,
                    num_verify_tokens=tier, verify_tokens_graph_key=tier,
                    verify_tokens_local=m, step_cpu_ms=12.0 if index else None)
               for index in range(127)]
    payload = dict(mode="compact", simulate_acc_len=1.0, verify_num_draft_tokens=16,
                   components=["core", "step_cpu_time"], records=records)
    return payload, receipt, prompt


def validate(sps_source, planner_source):
    checks = []
    for m in range(1, 17):
        if int(forced_fraction(m) * 15) != m - 1:
            raise AssertionError("fraction boundary")
        payload, receipt, prompt = fixture(m)
        result = measured_cells(payload, [receipt], [prompt], repeat=0, m=m)[0]
        assert result["steady_steps"] == 117
        assert result["actual_cap_rows_sum"] == min(m, 6) * 127
    checks.append("all 16 forced fractions preserve requested-M and distinct graph/cap meanings")
    payload, receipt, prompt = fixture(16)
    overlap = copy.deepcopy(payload)
    overlap["records"].append(dict(overlap["records"][-1], forward_ct=127))
    overlap_cell = measured_cells(overlap, [receipt], [prompt], repeat=0, m=16)[0]
    assert overlap_cell["discarded_overlap_tail_steps"] == 1
    assert overlap_cell["steady_steps"] == 117
    assert overlap_cell["request_verify_cycles"] == 127
    checks.append("one uncommitted overlap tail is attributed and excluded by request verify count")
    for description, change in (
        ("reject changed native budget", lambda row: row.update(budget=5)),
        ("reject wrong graph tier", lambda row: row.update(num_verify_tokens=6)),
        ("reject invalid host interval", lambda row: row.update(step_cpu_ms=0.0)),
        ("reject internal native record gap", lambda row: row.update(forward_ct=999)),
    ):
        invalid = copy.deepcopy(payload)
        change(invalid["records"][20])
        try:
            measured_cells(invalid, [receipt], [prompt], repeat=0, m=16)
        except ValueError:
            checks.append(description)
        else:
            raise AssertionError(description)
    with tempfile.TemporaryDirectory(prefix="hybrid-av-cost-synthetic-") as temporary:
        root = Path(temporary)
        samples = [dict(id=f"bin-{lower}") for lower in range(0, 65537, 8192)]
        write(root / "experiment.json", dict(repeats=3, samples=samples))
        cells = []
        for repeat in range(3):
            for lower in range(0, 65537, 8192):
                for m in range(1, 17):
                    # Synthetic monotone timings provide a known nonflat
                    # loader fixture; their values are never published as costs.
                    seconds = (0.011 + (0.0015 if m > 6 else 0) + lower / 1e9
                               + m / 1e7 + (repeat - 1) / 1e6)
                    cells.append(dict(repeat=repeat, sample_id=f"bin-{lower}", requested_m=m,
                        native_budget=m - 1, graph_tier=6 if m <= 6 else 16,
                        num_reqs=1, steady_steps=117, median_step_seconds=seconds,
                        ctx_bin_lower=lower))
        (root / "cells.jsonl").write_text("".join(json.dumps(cell) + "\n" for cell in cells))
        report = fit(root)
        assert report["cells"] == 432
        assert report["holdout"]["per_context"]["n"] == 144
        assert len(report["tables"]) == 10
        checks.append("complete 432-cell fit, heldout repeat and 10 native-schema tables")
        native = root / "native/srt/speculative/dspark_components"
        native.mkdir(parents=True)
        shutil.copy2(sps_source, native / "dspark_sps.py")
        shutil.copy2(planner_source, native / "dspark_planner.py")
        from check_native import check
        loaded = check(root / "native", root / "tables/equal-bin-bs1.json")
        checks.append("actual native loader and exact planner CPU functions accept 16 probes")
        checks.append("native planner selects distinct budgets for zero/shallow/deep survival")
        result = dict(state="passed", synthetic_only=True, measured_cost_table_created=False,
                      checks=checks, native=loaded)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sps-source", required=True, type=Path)
    parser.add_argument("--planner-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = validate(args.sps_source, args.planner_source)
    write(args.output, result)
    print(json.dumps(dict(state=result["state"], checks=len(result["checks"]), synthetic_only=True)))
