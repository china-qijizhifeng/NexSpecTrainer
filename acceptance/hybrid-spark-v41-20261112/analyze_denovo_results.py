"""Cross-check frozen DeNovoSWE receipts and summarize the measured population."""

import argparse
from array import array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def token_sha(ids):
    packed = array("q", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed.tobytes()).hexdigest()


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
                    upper = next(edge for edge in (4096, 8192, 16384, 32768, 65536, 131072, sys.maxsize) if ctx < edge)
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
        all_variants_same_allocation=summary["all_variants_same_allocation"],
        claim_limit="16 fixed validation continuations near 64K; unchanged short-suite calibrator; performance includes prefill and all requests; AL excludes prefill-only requests; no SWE task-success measurement")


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
