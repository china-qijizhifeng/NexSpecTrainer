"""Join CPU commit deltas, nsp receipts and native AV decisions on matching work."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)


def request_groups(records):
    groups = []
    for record in records:
        if record.get("step_cpu_ms") is None:
            groups.append([])
        if not groups:
            raise ValueError("native records lack prefill reset")
        groups[-1].append(record)
    return groups


def summarize(rows):
    output, cycles = sum(row["output_tokens"] for row in rows), sum(row["verify_cycles"] for row in rows)
    accepted, slots = sum(row["accepted_drafts"] for row in rows), sum(row["draft_slots"] for row in rows)
    decode_tokens = sum(row["decode_tokens"] for row in rows)
    decode_seconds = sum(row["decode_seconds"] for row in rows)
    http_seconds = sum(row["http_seconds"] for row in rows)
    graphs = Counter()
    for row in rows:
        graphs.update(row["graph_cycles"])
    wide = sum(count for width, count in graphs.items() if int(width) > 6)
    wide_short = sum(row["wide_short_cap_cycles"] for row in rows)
    return dict(requests=len(rows), source_groups=len({row["source_group"] for row in rows}),
        unique_prefixes=len({row["sample_id"] for row in rows}), output_tokens=output,
        verify_cycles=cycles, nsp_al=sum(row["al_output_tokens"] for row in rows) / cycles if cycles else None,
        accepted_drafts=accepted, actual_draft_slots=slots, cap_acceptance_rate=accepted / slots if slots else None,
        decode_output_tokens=decode_tokens, decode_seconds=decode_seconds,
        decode_tokens_per_second=decode_tokens / decode_seconds if decode_seconds else None,
        decode_intervals=sum(row["decode_intervals"] for row in rows),
        http_seconds=http_seconds, http_tokens_per_second=output / http_seconds if http_seconds else None,
        graph_cycles=dict(sorted(graphs.items())), wide_graph_fraction=wide / cycles if cycles else None,
        wide_graph_short_cap_cycles=wide_short, wide_graph_short_cap_fraction=wide_short / wide if wide else None,
        uncommitted_overlap_forwards=sum(row["overlap_forwards"] for row in rows),
        av_no_history_cycles=sum(row.get("av_no_history_cycles", 0) for row in rows),
        short_requests_without_decode_window=sum(not row["decode_intervals"] for row in rows),
        http_latency_p50_seconds=quantile([row["http_seconds"] for row in rows], .5),
        http_latency_p95_seconds=quantile([row["http_seconds"] for row in rows], .95))


def compare(rows, numerator, denominator, *, draws=2000):
    selected = {name: [row for row in rows if row["variant"] == name]
                for name in (numerator, denominator)}
    if not all(selected.values()):
        return None
    summaries = {name: summarize(value) for name, value in selected.items()}
    ratios = {metric: summaries[numerator][metric] / summaries[denominator][metric]
              for metric in ("decode_tokens_per_second", "http_tokens_per_second", "nsp_al")}
    by_repeat = {}
    for repeat in (1, 2, 3):
        parts = {name: [row for row in value if row["repeat"] == repeat] for name, value in selected.items()}
        if all(parts.values()):
            stats = {name: summarize(value) for name, value in parts.items()}
            by_repeat[str(repeat)] = {key: stats[numerator][key] / stats[denominator][key] for key in ratios}
    grouped = {name: {} for name in selected}
    for name, value in selected.items():
        for group in sorted({row["source_group"] for row in value}):
            grouped[name][group] = summarize([row for row in value if row["source_group"] == group])
    groups = sorted(set(grouped[numerator]) & set(grouped[denominator]))
    assert groups and set(grouped[numerator]) == set(grouped[denominator])
    generator = random.Random(42)
    sampled = defaultdict(list)
    for _ in range(draws):
        chosen = generator.choices(groups, k=len(groups))
        rates = {}
        for name in selected:
            parts = [grouped[name][group] for group in chosen]
            rates[name] = dict(
                decode_tokens_per_second=sum(part["decode_output_tokens"] for part in parts) /
                    sum(part["decode_seconds"] for part in parts),
                http_tokens_per_second=sum(part["output_tokens"] for part in parts) /
                    sum(part["http_seconds"] for part in parts))
        for key in rates[numerator]:
            sampled[key].append(rates[numerator][key] / rates[denominator][key])
    return dict(ratios=ratios, per_repeat_ratios=by_repeat,
        source_cluster_bootstrap_95_percent={key: [quantile(value, .025), quantile(value, .975)]
                                           for key, value in sampled.items()},
        bootstrap=dict(draws=draws, seed=42, clusters=len(groups),
                       unit="canonical source; retain all prefixes and repeats together; conditional on this allocation"))


def analyze(root, *, partial=False):
    root = Path(root)
    experiment, summary = read(root / "experiment.json"), read(root / "summary.json")
    if not partial:
        assert summary["state"] == "completed" and summary["completed"] == experiment["server_order"]
    expected = {row["id"]: row for row in experiment["samples"]}
    request_rows, passes = [], {}
    for label in summary["completed"]:
        variant, repeat = label.split("-")
        folder = root / label
        result = read(folder / "measured/result.json")
        receipts = jsonl(root / result["requests_file"])
        assert len(receipts) == len(expected) and {row["sample_id"] for row in receipts} == set(expected)
        payload = read(folder / "measured/native-records.json")
        assert payload.get("simulate_acc_len") is None and set(payload["components"]) == {"core", "step_cpu_time"}
        groups = request_groups(payload["records"])
        decode_receipts = [row for row in receipts if row["meta_info"]["spec_verify_ct"]]
        assert len(groups) == len(decode_receipts)
        groups_iter = iter(groups)
        pass_rows = []
        for receipt in receipts:
            meta = receipt["meta_info"]
            verify = meta["spec_verify_ct"]
            sample = expected[receipt["sample_id"]]
            assert receipt["sampling"]["temperature"] == 0 and not receipt["sampling"].get("ignore_eos", False)
            assert meta["num_retractions"] == meta["cached_tokens"] == 0
            hist = meta.get("spec_cap_lens_histogram", [])
            if not hist and variant == "dspark":
                # Static DSPARK passes no cap tensor, so native counters omit
                # this histogram. Verify its fixed horizon against the actual
                # response proposal count and every replay graph below.
                assert meta["spec_num_proposed_drafts"] == 5 * verify
                hist = [0] * 7
                hist[6] = verify
            assert sum(hist) == verify
            cycles, native = [], []
            overlap = 0
            av_no_history_cycles = 0
            if verify:
                key = hashlib.sha256(receipt["request_id"].encode()).hexdigest()
                observed = read(folder / "verify-cycles" / (key + ".json"))
                cycles = observed["cycles"]
                assert observed["request_id"] == receipt["request_id"] and len(cycles) == verify
                assert observed["prefill_tokens"] == 1
                assert 1 + sum(row["committed_output_tokens"] for row in cycles) == receipt["completion_tokens"]
                native = next(groups_iter)
                overlap = len(native) - verify
                assert overlap in (0, 1)
                assert all(right["forward_ct"] == left["forward_ct"] + 1 for left, right in zip(native, native[1:]))
                native = native[:verify]
                for index, cycle in enumerate(cycles):
                    assert cycle["cycle_id"] == index
                    assert cycle["ctx_len"] // 8192 == sample["bin"]["lower"] // 8192
                    assert native[index]["bs"] == native[index]["num_running_reqs"] == 1
                    assert native[index]["verify_tokens_graph_key"] == native[index]["num_verify_tokens"]
                    if variant != "dspark":
                        decision = native[index]
                        if decision.get("predicted_step_ms") is None:
                            # The nonblocking resolver deliberately uses native
                            # no-history when no valid source snapshot exists.
                            # Native clears the whole budget/prediction record;
                            # do not invent a cost or omit these measured cycles.
                            assert variant == "new" and experiment.get("variants", {}).get("new", {}).get("lookahead_verify")
                            assert "budget" not in decision and "predicted_theta" not in decision
                            assert decision.get("hybrid_lookahead_status") in {"cold", "unready", "short", "long"}
                            av_no_history_cycles += 1
                        else:
                            assert decision["predicted_step_ms"] > 0 and decision["predicted_theta"] > 0
                assert sum(row["accepted_draft_tokens"] for row in cycles) == meta["spec_num_correct_drafts"]
            else:
                assert receipt["completion_tokens"] == 1
            decode_tokens, decode_seconds, intervals = 0, 0., 0
            for index in range(8, max(8, len(cycles) - 2)):
                current, previous = cycles[index], cycles[index - 1]
                duration = current["committed_at_monotonic"] - previous["committed_at_monotonic"]
                assert 0 < duration < 1, "commit interval outside the declared steady window"
                decode_tokens += current["committed_output_tokens"]
                decode_seconds += duration
                intervals += 1
            graphs = Counter(str(row["num_verify_tokens"]) for row in native)
            assert not set(graphs) - ({"6"} if variant == "dspark" else {"6", "16"})
            wide_short = graphs.get("16", 0) - sum(hist[7:])
            assert wide_short >= 0
            row = dict(label=label, variant=variant, repeat=int(repeat), request_id=receipt["request_id"],
                sample_id=receipt["sample_id"], source_group=sample["source_group"], heldout=sample["heldout"],
                ctx_bin_lower=sample["bin"]["lower"], input_tokens=sample["tokens"],
                output_tokens=receipt["completion_tokens"], al_output_tokens=receipt["completion_tokens"] if verify else 0,
                verify_cycles=verify, accepted_drafts=meta.get("spec_num_correct_drafts", 0),
                draft_slots=sum((cap - 1) * count for cap, count in enumerate(hist)),
                decode_tokens=decode_tokens, decode_seconds=decode_seconds, decode_intervals=intervals,
                http_seconds=receipt["duration_seconds"], graph_cycles=dict(graphs),
                wide_short_cap_cycles=wide_short, overlap_forwards=overlap,
                av_no_history_cycles=av_no_history_cycles)
            pass_rows.append(row)
        stats = summarize(pass_rows)
        stage = result["result"]["stages"]["serving"]
        assert stage["complete"] and result["result"]["complete"]
        stats["nsp_performance"] = stage["performance"]
        passes[label] = stats
        request_rows.extend(pass_rows)
    populations, comparisons = {}, {}
    for name, rows in (("all_validation", request_rows), ("fold0_heldout", [row for row in request_rows if row["heldout"]])):
        populations[name] = {variant: summarize([row for row in rows if row["variant"] == variant])
                             for variant in ("dspark", "old", "new") if any(row["variant"] == variant for row in rows)}
        comparisons[name] = {numerator + "_over_" + denominator: compare(rows, numerator, denominator)
            for numerator, denominator in (("new", "old"), ("new", "dspark"), ("old", "dspark"))}
    return dict(state="partial" if partial else "completed", source_commit=experiment["source_commit"],
        server_order=experiment["server_order"], completed=summary["completed"], passes=passes,
        populations=populations, comparisons=comparisons,
        by_context={str(lower): {variant: summarize([row for row in request_rows
            if row["ctx_bin_lower"] == lower and row["variant"] == variant])
            for variant in ("dspark", "old", "new") if any(row["variant"] == variant for row in request_rows)}
            for lower in sorted({row["ctx_bin_lower"] for row in request_rows})},
        requests=request_rows, numerical_equivalence_tested=False,
        limitations=["CPU commit cadence measures steady decode delivery, not GPU span; identical observer in all variants.",
            "Decode excludes first8/last2 committed cycles. Short requests remain in HTTP and AL populations.",
            "Full validation overlaps eleven calibration fitting sources; report four-source/29-prefix heldout separately.",
            "One allocation and concurrency one; cluster-bootstrap intervals do not capture hardware/allocation variability.",
            "Greedy output lengths and expert routes can change; no fixed-trajectory equivalence or SWE quality claim."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = analyze(args.root, partial=args.partial)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["comparisons"]))
