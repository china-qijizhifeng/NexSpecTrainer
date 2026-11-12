"""Freeze real DeNovoSWE validation continuations near 64K, with no filler.

Each prompt is an original trajectory prefix [0, cut). The next token and the
preceding token must both belong to an assistant supervision span. Sampling is
fixed by instance/trajectory hashes before any model or n-gram measurement.
"""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
DATASET_REVISION = "a9c33019adbcd00c93e4fdd47c9dc3e4b851d35f"
DATASET = "wjn922-01/denovoswe-distill2767-deepseek-v4.1-flash-rollout8-instance720-trajectories4676"
SOURCE_SHA256 = "eae0dcea949f00faa5d3ee5151e2e4cfd8312c1e2cf97bfeb9309e471e570a20"
TARGET_TOKENS = 65536
RADIUS = 2048
REFERENCE_TOKENS = 512
MIN_ASSISTANT_CONTINUATION = 128
SEED = "hybrid-denovo-64k-v1"


def prepare_binned(source, manifest, cohort_path, split, encoder, tokenizer):
    cohort = json.loads(cohort_path.read_text())
    if cohort["dataset_revision"] != DATASET_REVISION:
        raise ValueError("context sweep cohort has the wrong dataset revision")
    selected = {row["provenance"]["trajectory_id"] for row in cohort["samples"]}
    samples = {row["trajectory_id"]: row for row in manifest["samples"] if row["trajectory_id"] in selected}
    if (len(samples) != cohort["count"] or len(selected) != cohort["count"]
            or len({row["instance_id"] for row in samples.values()}) != cohort["instances"]):
        raise ValueError("context sweep requires one frozen trajectory per distinct instance")
    ordered = [samples[row["provenance"]["trajectory_id"]] for row in cohort["samples"]]
    encoded = {}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            tid = row["trajectory_id"]
            if tid not in samples:
                continue
            sample = samples[tid]
            if row["instance_id"] != sample["instance_id"] or split[row["instance_id"]] != "validation":
                raise ValueError("context sweep changed the validation instance split")
            value = encode_record(row, encoder, tokenizer)
            ids, mask = value[:2]
            if (len(ids) != sample["num_tokens"] or token_sha(ids) != sample["token_sha256"]
                    or hashlib.sha256(mask.astype("u1").tobytes()).hexdigest() != sample["mask_sha256"]):
                raise ValueError("context sweep official complete tokens/mask differ from historical input")
            if tid in encoded:
                raise ValueError("duplicate context sweep trajectory")
            encoded[tid] = value
    if set(encoded) != selected:
        raise ValueError("source is missing a frozen context sweep trajectory")
    width = 8192
    prompts, receipts, exclusions = [], [], []
    bins = []
    for lower in range(0, 65536 + 1, width):
        upper = lower + width
        target = lower + width // 2 if lower < 65536 else 65536
        # Keep the entire 512-token continuation inside its original 8K bin;
        # the last bin uses the already validated 69632-token server capacity.
        maximum = min(upper - REFERENCE_TOKENS, 69632 - REFERENCE_TOKENS - 1)
        bins.append(dict(lower=lower, upper=upper, target=target))
        for sample in ordered:
            ids, mask, offsets, bounds, indices = encoded[sample["trajectory_id"]]
            supervised_prefix = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
            eligible = [cut for cut in range(max(1, lower), min(maximum, len(ids) - REFERENCE_TOKENS) + 1)
                        if mask[cut - 1] and
                        supervised_prefix[cut + MIN_ASSISTANT_CONTINUATION] - supervised_prefix[cut]
                        == MIN_ASSISTANT_CONTINUATION]
            if not eligible:
                exclusions.append(dict(trajectory_id=sample["trajectory_id"], instance_id=sample["instance_id"],
                    lower=lower, upper=upper, reason="no 128-token supervised assistant continuation fitting this context bin"))
                continue
            cut = min(eligible, key=lambda value: (abs(value - target), value))
            sample_id = sample["id"] + f"-ctx{lower}-{upper}-prefix-{cut}"
            provenance = dict(trajectory_id=sample["trajectory_id"], instance_id=sample["instance_id"],
                split="validation", source_token_offset=0, prefix_end=cut,
                full_trajectory_tokens=len(ids), full_token_sha256=sample["token_sha256"],
                full_mask_sha256=sample["mask_sha256"], prefix_token_sha256=token_sha(ids[:cut]),
                official_processed_message_index=int(bounds[indices[cut], 2]), source_role="assistant",
                previous_and_next_tokens_supervised=True, next_source_character_offset=int(offsets[cut, 0]),
                continuation_kind="assistant token continuation; may start inside reasoning/content/tool-call",
                recorded_assistant_continuation_tokens_at_least=MIN_ASSISTANT_CONTINUATION,
                ctx_bin=dict(lower=lower, upper=upper), target_tokens=target)
            prompts.append(dict(id=sample_id, suite=f"denovo-swe-ctx-{lower}-{upper}",
                                input_ids=ids[:cut], provenance=provenance))
            receipts.append(dict(id=sample_id, input_tokens=cut, provenance=provenance,
                reference_next_tokens=ids[cut:cut + REFERENCE_TOKENS],
                reference_scope="recorded trajectory continuation; not the greedy-serving equality reference"))
        print(json.dumps(dict(ctx_bin=[lower, upper], selected=sum(
            row["provenance"]["ctx_bin"]["lower"] == lower for row in prompts))), flush=True)
    selection = dict(cohort_manifest_sha256=sha(cohort_path), cohort_instances=cohort["instances"],
        cohort_trajectories=len(selected), ctx_bin_width=width, ctx_bins=bins,
        maximum_output_tokens=REFERENCE_TOKENS, one_prefix_per_instance_per_bin=True,
        minimum_recorded_assistant_continuation_tokens=MIN_ASSISTANT_CONTINUATION,
        criterion="nearest supervised assistant continuation to bin target with at least 128 supervised tokens remaining; full prefix from zero; 512-token budget remains inside bin and server capacity",
        outcome_independent=True, exclusions_retained=True)
    return prompts, receipts, exclusions, selection


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def order(value):
    return hashlib.sha256((SEED + ":" + value).encode()).hexdigest()


def token_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def encode_record(row, encoder, tokenizer):
    messages = [{k: v for k, v in message.items() if v is not None}
                for message in row["messages"]]
    if messages[0]["role"] != "system" or messages[0]["content"] != row["system"]:
        raise ValueError("source system message differs from its frozen encoding contract")
    messages[0]["tools"] = json.loads(row["tools"])
    spans = []
    cursor = len(encoder.bos_token)
    original = encoder.render_message

    def observe(index, processed, **kwargs):
        nonlocal cursor
        text = original(index, processed, **kwargs)
        if processed[index]["role"] == "assistant" and processed[index].get("loss_mask", 0) == 1:
            spans.append((cursor, cursor + len(text), index))
        cursor += len(text)
        return text

    encoder.render_message = observe
    try:
        text = encoder.encode_messages(messages, thinking_mode="thinking",
                                       drop_thinking=False, reasoning_effort=75)
    finally:
        encoder.render_message = original
    if cursor != len(text) or not spans:
        raise ValueError("official renderer span accounting failed")
    encoded = tokenizer.encode(text, add_special_tokens=False)
    offsets = np.asarray(encoded.offsets, dtype=np.int64)
    bounds = np.asarray(spans, dtype=np.int64)
    indices = np.searchsorted(bounds[:, 0], offsets[:, 0], side="right") - 1
    mask = ((indices >= 0) & (offsets[:, 1] > offsets[:, 0])
            & (offsets[:, 1] <= bounds[indices.clip(min=0), 1]))
    return encoded.ids, mask, offsets, bounds, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--full-input-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--cohort-manifest", type=Path,
                        help="Sweep each 8K bin of these exact frozen validation trajectories")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    source = args.data_root / "data/source.parquet"
    if sha(source) != SOURCE_SHA256:
        raise ValueError("DeNovoSWE source parquet differs from the frozen revision")
    pins = json.loads((args.data_root / "evidence/tokenizer-template-pin.json").read_text())
    if pins["revision"] != REVISION:
        raise ValueError("wrong official V4.1 encoding revision")
    for name, digest in pins["files"].items():
        if sha(args.snapshot / name) != digest:
            raise ValueError(f"official encoding file changed: {name}")
    split_file = args.data_root / "evidence/instance-split-v1.json"
    split = json.loads(split_file.read_text())["instances"]
    manifest = json.loads(args.full_input_manifest.read_text())
    if manifest["dataset_revision"] != DATASET_REVISION:
        raise ValueError("wrong historical full-input manifest revision")
    spec = importlib.util.spec_from_file_location("official_v41", args.snapshot / "encoding/encoding.py")
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    if args.cohort_manifest:
        prompts, receipts, exclusions, selection = prepare_binned(
            source, manifest, args.cohort_manifest, split, encoder, tokenizer)
        publish_inputs(args, manifest, pins, split_file, prompts, receipts, exclusions, selection)
        return
    candidates = defaultdict(list)
    for sample in manifest["samples"]:
        if split[sample["instance_id"]] != sample["split"]:
            raise ValueError("historical trace split differs from the instance split")
        if sample["split"] == "validation" and sample["num_tokens"] >= TARGET_TOKENS + REFERENCE_TOKENS:
            candidates[sample["instance_id"]].append(sample)
    # Read only candidate instances; no held-out test trajectory is rendered.
    source_rows = {}
    wanted = {sample["trajectory_id"] for group in candidates.values() for sample in group}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if row["trajectory_id"] in wanted:
                if row["trajectory_id"] in source_rows:
                    raise ValueError("source has duplicate trajectory IDs")
                source_rows[row["trajectory_id"]] = row
    if set(source_rows) != wanted:
        raise ValueError("source parquet is missing frozen candidate trajectories")
    prompts, receipts, exclusions = [], [], []
    for instance in sorted(candidates, key=order):
        for sample in sorted(candidates[instance], key=lambda entry: order(entry["trajectory_id"])):
            row = source_rows.pop(sample["trajectory_id"])
            ids, mask, offsets, bounds, indices = encode_record(row, encoder, tokenizer)
            mask_digest = hashlib.sha256(mask.astype("u1").tobytes()).hexdigest()
            if (len(ids) != sample["num_tokens"] or token_sha(ids) != sample["token_sha256"]
                    or mask_digest != sample["mask_sha256"]):
                raise ValueError("fresh official encoding differs from historical complete tokens/mask")
            eligible = [cut for cut in range(TARGET_TOKENS - RADIUS, TARGET_TOKENS + RADIUS + 1)
                        if cut + REFERENCE_TOKENS <= len(ids) and mask[cut - 1] and mask[cut]]
            if not eligible:
                exclusions.append(dict(id=sample["id"], reason="no assistant continuation within 64K +/- 2048"))
                continue
            cut = min(eligible, key=lambda value: (abs(value - TARGET_TOKENS), value))
            # Official preprocessing merges tool results, so rendered indices
            # refer to its processed messages, not the source message array.
            message_index = int(bounds[indices[cut], 2])
            sample_id = sample["id"] + f"-prefix-{cut}"
            provenance = dict(trajectory_id=sample["trajectory_id"], instance_id=instance,
                split="validation", source_token_offset=0, prefix_end=cut,
                full_trajectory_tokens=len(ids), full_token_sha256=sample["token_sha256"],
                full_mask_sha256=mask_digest, prefix_token_sha256=token_sha(ids[:cut]),
                official_processed_message_index=message_index, source_role="assistant",
                previous_and_next_tokens_supervised=True,
                next_source_character_offset=int(offsets[cut, 0]),
                continuation_kind="assistant token continuation; may start inside reasoning/content/tool-call")
            prompts.append(dict(id=sample_id, suite="denovo-swe-validation-64k",
                                input_ids=ids[:cut], provenance=provenance))
            receipts.append(dict(id=sample_id, input_tokens=cut, provenance=provenance,
                reference_next_tokens=ids[cut:cut + REFERENCE_TOKENS],
                reference_scope="recorded trajectory continuation; not the greedy-serving equality reference"))
            print(json.dumps(dict(selected=len(prompts), id=sample_id, instance=instance,
                                  input_tokens=cut)), flush=True)
            break
        if len(prompts) == args.count:
            break
    if len(prompts) != args.count:
        raise ValueError("not enough disjoint validation instances with eligible continuations")
    selection = dict(seed=SEED, order="sha256(seed:instance), then sha256(seed:trajectory)",
        target_tokens=TARGET_TOKENS, radius=RADIUS, one_prefix_per_instance=True,
        criterion="nearest assistant continuation to target; two adjacent supervised tokens; at least 512 recorded tokens remain",
        outcome_independent=True, eligible_instances=len(candidates), eligible_trajectories=len(wanted))
    publish_inputs(args, manifest, pins, split_file, prompts, receipts, exclusions, selection)


def publish_inputs(args, manifest, pins, split_file, prompts, receipts, exclusions, selection):
    prompt_path = args.output_dir / "measured-prompts.jsonl"
    prompt_path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in prompts))
    result = dict(dataset=DATASET, dataset_revision=DATASET_REVISION,
        source_parquet_sha256=SOURCE_SHA256, source_parquet_rows=4676,
        split_sha256=sha(split_file), historical_input_manifest_sha256=sha(args.full_input_manifest),
        official_encoding=pins, encoding_options=dict(thinking_mode="thinking", drop_thinking=False,
            reasoning_effort=75, add_special_tokens=False),
        selection=selection,
        count=len(prompts), instances=len({row["provenance"]["instance_id"] for row in prompts}),
        input_lengths=sorted(set(len(row["input_ids"]) for row in prompts)),
        original_split_counts=manifest["counts"], exclusions=exclusions,
        prompts_sha256=sha(prompt_path), samples=receipts,
        scope="real validation prefixes starting at original token 0; no filler; finite serving pilot, no SWE task-success measurement")
    (args.output_dir / "inputs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("samples", "official_encoding")}))


if __name__ == "__main__":
    main()
