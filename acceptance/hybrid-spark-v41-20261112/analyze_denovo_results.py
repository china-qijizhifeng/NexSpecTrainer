"""Cross-check frozen DeNovoSWE receipts and summarize the measured population."""

import argparse
from array import array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def token_sha(ids):
    packed = array("q", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed.tobytes()).hexdigest()


def context_bin_report(folder, inputs, outputs, width=8192):
    """Pool native cycles at their actual start context, keeping empty bins."""
    if width <= 0:
        raise ValueError("context bin width must be positive")
    bins = []
    highest = max(len(row["input_ids"]) + row["completion_tokens"]
                  for rows in outputs.values() for row in rows.values())
    for lower in range(0, (highest // width + 1) * width, width):
        variants = {}
        for variant, rows in outputs.items():
            selected = [row for row in rows.values() if lower <= len(row["input_ids"]) + 1 < lower + width]
            latencies = [row["duration_seconds"] for row in selected]
            tokens = sum(row["completion_tokens"] for row in selected)
            variants[variant] = dict(requests=len(selected), output_tokens=tokens,
                request_http_seconds=sum(latencies),
                output_tokens_per_http_second=tokens / sum(latencies) if latencies else None,
                request_latency_p50_seconds=statistics.median(latencies) if latencies else None)
        bins.append(dict(lower=lower, upper=lower + width, variants=variants))
    for variant in ("dspark", "hybrid"):
        observed = read(folder / variant / "observed-measured-cycles.json")
        counters = [dict(verify_cycles=0, verify_committed_tokens=0, initial_prefill_tokens=0,
            prefill_only_requests=0, long_commits=0, maximum_commit=0, ctx_min=None, ctx_max=None) for _ in bins]
        for row in observed:
            receipt = outputs[variant][row["sample_id"]]
            declared = next(item["provenance"].get("ctx_bin") for item in inputs["samples"] if item["id"] == row["sample_id"])
            first_bin = (len(receipt["input_ids"]) + row["prefill_tokens"]) // width
            if not row["cycles"]:
                counters[first_bin]["prefill_only_requests"] += 1
                continue
            counters[first_bin]["initial_prefill_tokens"] += row["prefill_tokens"]
            for cycle in row["cycles"]:
                ctx, committed = cycle["ctx_len"], cycle["committed_output_tokens"]
                if declared and not declared["lower"] <= ctx < declared["upper"]:
                    raise ValueError("observed verify context escaped its frozen 8K bin")
                counter = counters[ctx // width]
                counter["verify_cycles"] += 1
                counter["verify_committed_tokens"] += committed
                counter["long_commits"] += int(committed > 6)
                counter["maximum_commit"] = max(counter["maximum_commit"], committed)
                counter["ctx_min"] = ctx if counter["ctx_min"] is None else min(counter["ctx_min"], ctx)
                counter["ctx_max"] = ctx if counter["ctx_max"] is None else max(counter["ctx_max"], ctx)
        for entry, counter in zip(bins, counters, strict=True):
            count = counter["verify_cycles"]
            numerator = counter["verify_committed_tokens"] + counter["initial_prefill_tokens"]
            entry["variants"][variant].update(counter,
                al=dict(numerator=numerator, denominator=count, value=numerator / count if count else None),
                mean_verify_commit=counter["verify_committed_tokens"] / count if count else None)
    for entry in bins:
        ids = [sample_id for sample_id, row in outputs["target"].items()
               if entry["lower"] <= len(row["input_ids"]) + 1 < entry["upper"]]
        entry["equal_requests"] = {first + "-vs-" + second: sum(
            outputs[first][sample_id]["output_ids"] == outputs[second][sample_id]["output_ids"] for sample_id in ids)
            for first, second in (("target", "dspark"), ("target", "hybrid"), ("dspark", "hybrid"))}
    return dict(width=width, intervals="lower inclusive, upper exclusive; K=1024 tokens",
        al_definition="committed verify output plus initial prefill token of verified requests / verify cycles; prefill assigned to first cycle's actual bin; prefill-only excluded",
        performance_definition="output tokens / sum of nonstreaming HTTP request durations in each bin; includes prefill; no TTFT/TPOT",
        bins=bins)


def summarize(folder):
    summary = read(folder / "summary.json")
    inputs = read(folder / "inputs.json")
    expected = {row["id"]: row for row in inputs["samples"]}
    outputs, variants = {}, {}
    for variant in ("target", "dspark", "hybrid"):
        stage = summary["results"][variant]
        status = read(folder / variant / "measured-show.stdout")
        attempt = folder / "nsp/runs" / status["id"] / "attempts/0001"
        rows = {row["sample_id"]: row for row in map(json.loads, (attempt / "requests.jsonl").read_text().splitlines())}
        if (status["state"] != "succeeded" or not stage["complete"]
                or set(rows) != set(expected) or stage["request_count"] != len(expected)
                or stage["prompts_sha256"] != inputs["prompts_sha256"]):
            raise ValueError("incomplete serving result or changed sample population")
        for sample_id, row in rows.items():
            provenance = expected[sample_id]["provenance"]
            if (len(row["input_ids"]) != expected[sample_id]["input_tokens"]
                    or token_sha(row["input_ids"]) != provenance["prefix_token_sha256"]
                    or len(row["output_ids"]) != row["completion_tokens"]):
                raise ValueError("request does not retain the frozen tokens")
        outputs[variant] = rows
        count = sum(row["completion_tokens"] for row in rows.values())
        if count != stage["performance"]["completion_tokens"]:
            raise ValueError("performance output count differs from raw receipts")
        report = dict(nsp_run=status["id"], source_commit=status["manifest"]["commit"],
            requests=len(rows), output_tokens=count, performance=stage["performance"],
            input_tokens_min=min(len(row["input_ids"]) for row in rows.values()),
            input_tokens_max=max(len(row["input_ids"]) for row in rows.values()))
        if variant != "target":
            observations = read(folder / variant / "observed-measured-cycles.json")
            if {row["sample_id"] for row in observations} != set(rows):
                raise ValueError("native observations are missing requests")
            hist, bins, requests_summary = Counter(), defaultdict(lambda: [0, 0]), []
            verify_count = committed = verified_outputs = prefill_only = long_continued = 0
            contexts = []
            for observation in observations:
                row = rows[observation["sample_id"]]
                cycles = observation["cycles"]
                if len(cycles) != row["meta_info"]["spec_verify_ct"]:
                    raise ValueError("native and HTTP verify counts differ")
                emitted = sum(cycle["committed_output_tokens"] for cycle in cycles)
                if observation["prefill_tokens"] + emitted != row["completion_tokens"]:
                    raise ValueError("native and HTTP output counts differ")
                if not cycles:
                    prefill_only += 1
                else:
                    verified_outputs += row["completion_tokens"]
                previous = len(row["input_ids"]) + observation["prefill_tokens"]
                for index, cycle in enumerate(cycles):
                    ctx, tokens = cycle["ctx_len"], cycle["committed_output_tokens"]
                    if ctx != previous or tokens > (16 if variant == "hybrid" else 6):
                        raise ValueError("invalid native context advancement or commit width")
                    previous += tokens
                    hist[tokens] += 1
                    contexts.append(ctx)
                    upper = (ctx // 8192 + 1) * 8192
                    bins[upper][0] += tokens
                    bins[upper][1] += 1
                    if tokens > 6 and index + 1 < len(cycles) and cycles[index + 1]["committed_output_tokens"] > 0:
                        long_continued += 1
                verify_count += len(cycles)
                committed += emitted
                requests_summary.append(dict(sample_id=observation["sample_id"],
                    input_tokens=len(row["input_ids"]), output_tokens=row["completion_tokens"],
                    verify_cycles=len(cycles), al=row["completion_tokens"] / len(cycles) if cycles else None,
                    latency_seconds=row["duration_seconds"]))
            metric = stage["overall"]["al"]
            if metric["numerator"] != verified_outputs or metric["denominator"] != verify_count:
                raise ValueError("reported AL differs from independently pooled native counters")
            report.update(al=metric, verified_requests=len(rows) - prefill_only,
                prefill_only_requests=prefill_only, verify_committed_tokens=committed,
                mean_verify_commit=committed / verify_count if verify_count else None,
                maximum_commit=max(hist, default=0), commit_histogram=dict(sorted(hist.items())),
                commits_over_six=sum(n for tokens, n in hist.items() if tokens > 6),
                long_commits_followed_by_decode=long_continued,
                observed_ctx_min=min(contexts) if contexts else None,
                observed_ctx_max=max(contexts) if contexts else None,
                context_bins=[dict(upper_exclusive=upper, verify_cycles=values[1],
                    committed_tokens=values[0], mean_verify_commit=values[0] / values[1])
                    for upper, values in sorted(bins.items())], requests_summary=requests_summary)
        variants[variant] = report
    comparisons = {}
    for first, second in (("target", "dspark"), ("target", "hybrid"), ("dspark", "hybrid")):
        differences = []
        for sample_id in expected:
            left, right = outputs[first][sample_id]["output_ids"], outputs[second][sample_id]["output_ids"]
            if left != right:
                index = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
                differences.append(dict(sample_id=sample_id, first_divergence=index,
                    baseline_tokens=left[index:index + 8], candidate_tokens=right[index:index + 8],
                    baseline_length=len(left), candidate_length=len(right)))
        comparisons[first + "-vs-" + second] = dict(equal_requests=len(expected) - len(differences),
            total_requests=len(expected), differences=differences)
    return dict(gate_passed=summary["passed"], error=summary.get("error"),
        prompts_sha256=inputs["prompts_sha256"], dataset=inputs["dataset"],
        dataset_revision=inputs["dataset_revision"], variants=variants, comparisons=comparisons,
        context_bins_8k=context_bin_report(folder, inputs, outputs),
        all_variants_same_allocation=summary["all_variants_same_allocation"],
        claim_limit=inputs["scope"] + "; unchanged short-suite calibrator; performance includes prefill and all requests; AL excludes prefill-only requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.full_model_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({variant: {key: value for key, value in values.items()
        if key not in ("requests_summary", "commit_histogram", "context_bins")}
        for variant, values in report["variants"].items()}))


if __name__ == "__main__":
    main()
