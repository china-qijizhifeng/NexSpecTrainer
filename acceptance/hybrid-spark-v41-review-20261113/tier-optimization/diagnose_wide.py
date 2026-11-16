"""Replay exact visible prefixes to bound avoidable wide AV graph rounds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent / "calibrated-throughput"))
from analyze_benchmark import jsonl, read, request_groups
from specforge.hybrid.replay import scan_visible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment = read(args.root / "experiment.json")
    samples = {row["id"]: row for row in experiment["samples"]}
    totals, bins, requests = Counter(), defaultdict(Counter), []
    for label in ("new-1", "new-2", "new-3"):
        folder = args.root / label
        result = read(folder / "measured/result.json")
        receipts = jsonl(args.root / result["requests_file"])
        groups = iter(request_groups(read(folder / "measured/native-records.json")["records"]))
        for receipt in receipts:
            count = receipt["meta_info"]["spec_verify_ct"]
            if not count:
                continue
            key = hashlib.sha256(receipt["request_id"].encode()).hexdigest()
            cycles = read(folder / "verify-cycles" / (key + ".json"))["cycles"]
            native = next(groups)
            assert len(native) - count in (0, 1) and len(cycles) == count
            visible = np.asarray(receipt["input_ids"] + receipt["output_ids"], dtype=np.int64)
            expected_length = len(receipt["input_ids"]) + 1
            stats, lengths = Counter(), []
            for index, (cycle, plan) in enumerate(zip(cycles, native, strict=False)):
                assert cycle["ctx_len"] == expected_length
                expected_length += cycle["committed_output_tokens"]
                ngram = scan_visible(visible[:cycle["ctx_len"]])
                length = len(ngram.tokens)
                lengths.append(length)
                stats["cycles"] += 1
                wide = plan["num_verify_tokens"] > 6
                if not wide:
                    continue
                stats["wide"] += 1
                stats["wide_first_cycle" if index == 0 else "wide_cached_cycle"] += 1
                if length <= 5:
                    stats["wide_ngram_short"] += 1
                    stats["wide_ngram_short_first" if index == 0 else "wide_ngram_short_cached"] += 1
                    if index >= 2 and lengths[index - 2] > 5:
                        stats["wide_ngram_short_after_lagged_long"] += 1
                else:
                    stats["wide_ngram_long"] += 1
            histogram = receipt["meta_info"]["spec_cap_lens_histogram"]
            stats["wide_short_cap"] = stats["wide"] - sum(histogram[7:])
            # Every chain is at least the MTP horizon. A short n-gram cannot
            # extend it, so these rounds are a subset of short actual caps.
            assert stats["wide_ngram_short"] <= stats["wide_short_cap"]
            totals.update(stats)
            bins[str(samples[receipt["sample_id"]]["bin"]["lower"])].update(stats)
            requests.append(dict(label=label, sample_id=receipt["sample_id"], **stats))
        print(label, dict(totals), flush=True)
    result = dict(totals=totals, by_context=bins, requests=requests,
        safe_cached_coverage_of_wide_short=totals["wide_ngram_short_cached"] / totals["wide_short_cap"],
        limitations=["No per-cycle cap or MTP token telemetry; long-gram short-cap rounds cannot be attributed to contains or budget separately.",
                     "Replay uses current-round visible prefix; no future output is scanned.",
                     "Savings are an upper bound before lookahead transport and graph overhead."])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"}, indent=2))


if __name__ == "__main__":
    main()
