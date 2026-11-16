"""Analyze archived DeNovo receipts and scheduler intervals; never launch a workload."""

import argparse
from collections import Counter
import hashlib
from itertools import accumulate
import json
from math import fsum
from pathlib import Path
import re
import statistics


VARIANTS = ("dspark", "hybrid")
BIN_WIDTH = 8192


def read(path):
    return json.loads(path.read_text())


def distribution(values):
    return dict(count=len(values), sum=fsum(values), mean=statistics.mean(values),
                median=statistics.median(values), minimum=min(values), maximum=max(values))


def change(candidate, baseline):
    return dict(difference=candidate - baseline, percent=100 * (candidate / baseline - 1))


def aggregate(rows):
    tokens = sum(row["completion_tokens"] for row in rows)
    cycles = sum(row["meta_info"]["spec_verify_ct"] for row in rows)
    server = fsum(row["meta_info"]["e2e_latency"] for row in rows)
    http = fsum(row["duration_seconds"] for row in rows)
    return dict(requests=len(rows), output_tokens=tokens, verify_cycles=cycles,
                al=tokens / cycles, server_e2e_seconds=server, request_http_seconds=http,
                http_minus_server_seconds=http - server,
                output_tokens_per_server_second=tokens / server,
                output_tokens_per_http_second=tokens / http)


def decode_groups(path):
    """Group serial requests by prefill/decode transitions, retaining chunk sizes."""
    groups = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if "Prefill batch," in line:
            if not groups or groups[-1]["decode"]:
                groups.append(dict(chunks=[], decode=[], first_line=line_number))
            if int(re.search(r"#cached-token: (\d+)", line)[1]) != 0:
                raise ValueError("prefix-copy reconstruction requires disabled prefix caching")
            groups[-1]["chunks"].append(int(re.search(r"#new-token: (\d+)", line)[1]))
        elif "Decode batch," in line:
            if not groups or int(re.search(r"#running-req: (\d+)", line)[1]) != 1:
                raise ValueError("interval reconstruction requires one serial request")
            accepted = float(re.search(r"accept len: ([0-9.]+)", line)[1])
            throughput = float(re.search(r"gen throughput \(token/s\): ([0-9.]+)", line)[1])
            cap = re.search(r"cap len: ([0-9.]+)", line)
            if not accepted.is_integer() or accepted <= 0 or throughput <= 0:
                raise ValueError("invalid single-round log counters")
            groups[-1]["decode"].append(dict(line=line_number,
                interval_ms=1000 * accepted / throughput,
                cap=int(float(cap[1])) if cap else None, cuda_graph="cuda graph: True" in line))
    return groups


def analyze(folder, kernel_path):
    summary = read(folder / "summary.json")
    if not summary["all_variants_same_allocation"]:
        raise ValueError("performance comparison requires the same allocation")
    requests, infos, groups, variants, hashes = {}, {}, {}, {}, {}
    expected_ids = [sample["id"] for sample in read(folder / "inputs.json")["samples"]]
    for variant in VARIANTS:
        directory = folder / variant
        status = read(directory / "measured-show.stdout")
        info = read(directory / "server-info.json")
        launch = read(directory / "launch.json")
        if (status["state"] != "succeeded" or info["max_running_requests"] != 1
                or info["decode_log_interval"] != 1
                or launch["environment"]["SGLANG_RAGGED_VERIFY_MODE"] != "static"):
            raise ValueError("unexpected measured run or scheduler configuration")
        path = folder / "nsp/runs" / status["id"] / "attempts/0001/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if [row["sample_id"] for row in rows] != expected_ids:
            raise ValueError("measured population or request order changed")
        observed = read(directory / "observed-measured-cycles.json")
        if [row["sample_id"] for row in observed] != expected_ids:
            raise ValueError("native observation order changed")
        for row, observation in zip(rows, observed, strict=True):
            if (len(observation["cycles"]) != row["meta_info"]["spec_verify_ct"]
                    or observation["prefill_tokens"] + sum(
                        cycle["committed_output_tokens"] for cycle in observation["cycles"])
                    != row["completion_tokens"]):
                raise ValueError("native counters differ from request receipts")
        raw_groups = decode_groups(directory / "server.log")
        if len(raw_groups) != len(rows) + 2:
            raise ValueError("expected server warmup, nsp warmup and measured requests")
        groups[variant] = raw_groups[2:]
        diagnostics, intervals, extras, histogram = [], [], Counter(), Counter()
        for row, group in zip(rows, groups[variant], strict=True):
            prompt = len(row["input_ids"])
            if sum(group["chunks"]) != prompt:
                raise ValueError("server prefill order differs from frozen requests")
            inner = group["decode"][1:-1]
            extra = len(group["decode"]) - row["meta_info"]["spec_verify_ct"]
            if not inner or extra not in (0, 1) or not all(item["cuda_graph"] for item in inner):
                raise ValueError("unexpected decode boundaries or graph fallback")
            extras[extra] += 1
            values = [item["interval_ms"] for item in inner]
            intervals.extend(values)
            diagnostics.append(dict(sample_id=row["sample_id"], input_tokens=prompt,
                first_prefill_log_line=group["first_line"], prefill_chunks=group["chunks"],
                decode_log_count=len(group["decode"]), native_verify_cycles=row["meta_info"]["spec_verify_ct"],
                interior_scheduler_interval_ms=distribution(values)))
            if variant == "hybrid":
                counts = row["meta_info"]["spec_cap_lens_histogram"]
                if sum(counts) != row["meta_info"]["spec_verify_ct"]:
                    raise ValueError("cap histogram differs from verify count")
                histogram.update({cap: count for cap, count in enumerate(counts) if count})
        pooled = aggregate(rows)
        verify_width = info["speculative_num_draft_tokens"]
        report = dict(nsp_run=status["id"], source_commit=status["manifest"]["commit"],
            pooled=pooled, verify_width=verify_width,
            rows_for_recorded_verify_cycles=pooled["verify_cycles"] * verify_width,
            interior_scheduler_interval_ms=distribution(intervals),
            log_count_minus_native_cycles_histogram=dict(sorted(extras.items())),
            request_diagnostics=diagnostics)
        if histogram:
            cap_rows = sum(cap * count for cap, count in histogram.items())
            full_rows = report["rows_for_recorded_verify_cycles"]
            report["cap"] = dict(histogram=dict(sorted(histogram.items())),
                cap_six_fraction=histogram[6] / pooled["verify_cycles"],
                cap_sixteen_fraction=histogram[16] / pooled["verify_cycles"],
                cap_rows=cap_rows, mean_cap=cap_rows / pooled["verify_cycles"],
                padded_rows=full_rows - cap_rows, padded_fraction=(full_rows - cap_rows) / full_rows)
        for relative in (Path(variant) / "server.log", path.relative_to(folder),
                         Path(variant) / "server-info.json", Path(variant) / "launch.json",
                         Path(variant) / "observed-measured-cycles.json"):
            hashes[str(relative)] = hashlib.sha256((folder / relative).read_bytes()).hexdigest()
        requests[variant], infos[variant], variants[variant] = rows, info, report
    if any(left["input_ids"] != right["input_ids"] for left, right in zip(
            requests["dspark"], requests["hybrid"], strict=True)):
        raise ValueError("variants did not use identical prefixes")

    cohorts = {}
    pairs = list(zip(requests["dspark"], requests["hybrid"], strict=True))
    for name, predicate in (
        ("all", lambda left, right: True),
        ("both_output_512", lambda left, right: left["completion_tokens"] == right["completion_tokens"] == 512),
        ("equal_output_length", lambda left, right: left["completion_tokens"] == right["completion_tokens"]),
        ("identical_output_ids", lambda left, right: left["output_ids"] == right["output_ids"]),
    ):
        selected = [pair for pair in pairs if predicate(*pair)]
        dspark, hybrid = (aggregate([pair[i] for pair in selected]) for i in (0, 1))
        cohorts[name] = dict(dspark=dspark, hybrid=hybrid,
            change_hybrid_vs_dspark={key: change(hybrid[key], dspark[key]) for key in (
                "output_tokens", "verify_cycles", "al", "server_e2e_seconds", "output_tokens_per_http_second")},
            sample_ids=[left["sample_id"] for left, _ in selected])

    bins = []
    for lower in range(0, 73728, BIN_WIDTH):
        stats = {}
        for variant in VARIANTS:
            selected = [(row, group) for row, group in zip(requests[variant], groups[variant], strict=True)
                        if lower <= len(row["input_ids"]) + 1 < lower + BIN_WIDTH]
            values = [item["interval_ms"] for _, group in selected for item in group["decode"][1:-1]]
            stats[variant] = dict(requests=len(selected), scheduler_interval_ms=distribution(values))
        bins.append(dict(lower=lower, upper=lower + BIN_WIDTH, variants=stats,
            median_interval_change=change(stats["hybrid"]["scheduler_interval_ms"]["median"],
                                          stats["dspark"]["scheduler_interval_ms"]["median"])))
    kernel = read(kernel_path)
    timing = next(row for row in kernel["timings"] if row["context_length"] == 65536 and row["batch"] == 1)
    copied = sum(sum(accumulate(group["chunks"])) for group in groups["hybrid"])
    prompt_tokens = sum(len(row["input_ids"]) for row in requests["hybrid"])
    copies_64k = sum(accumulate([4096] * 16))
    hashes["../kernel-artifacts/kernel-results.json"] = hashlib.sha256(kernel_path.read_bytes()).hexdigest()
    return dict(schema_version=1, methodology=dict(
        request_timing="Summed archived server e2e or HTTP request durations, including full prefill.",
        cohorts="Post-hoc diagnostics, not controlled reruns; equal length does not imply equal content.",
        scheduler_intervals="With concurrency=1 and log_interval=1, 1000*logged_accept_len/logged_gen_throughput reconstructs the scheduler inter-log interval. Drop both warmup groups and first/last decode log per request. Rounded log values, not CUDA stage timings or one-to-one native cycles.",
        row_counts="Configured noncompact width times recorded native cycles. Excludes warmup and possible uncommitted pipeline work; caps constrain acceptance, not target forward shape.",
        component_attribution="No profiler or phase CUDA timers; differences cannot be divided into component percentages."),
        variants=variants, cohorts=cohorts, context_bins_8k=bins,
        microbenchmark=dict(runtime=kernel["runtime"], timings=kernel["timings"],
            scan64k_ms=timing["mean_cuda_milliseconds"],
            scan64k_ms_times_recorded_cycles_seconds=timing["mean_cuda_milliseconds"] * variants["hybrid"]["pooled"]["verify_cycles"] / 1000,
            limit="Independent warmed eager scan microbenchmark; multiplication is a scale comparison, not serving attribution."),
        prefill_history_copy_model=dict(measured_prefix_tokens=prompt_tokens,
            modeled_cumulative_prefix_tokens=copied, amplification=copied / prompt_tokens,
            modeled_int32_bytes_per_rank=4 * copied, exact64k_chunk4096_copied_tokens=copies_64k,
            exact64k_amplification=copies_64k / 65536,
            limit="Modeled from cumulative prefix seeding code and logged chunks with zero cached tokens; no H2D/CPU time measurement."),
        input_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-model-dir", type=Path, required=True)
    parser.add_argument("--kernel-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.full_model_dir, args.kernel_results)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: {key: value for key, value in row.items() if key != "sample_ids"}
                      for name, row in result["cohorts"].items()}, indent=2))


if __name__ == "__main__":
    main()
