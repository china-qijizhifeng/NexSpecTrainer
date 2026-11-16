"""Fit conditional n-gram acceptance from exact, source-grouped T=0 traces."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .replay import replay_chains


def replay_rows(traces, *, stride=1):
    """Compatibility iterator; labels stop when candidate and target diverge."""
    for sample, _, _, features, labels in replay_chains(traces, stride=stride):
        for row, label in zip(features, labels):
            yield sample, row.tolist(), float(label)


def _field(row, name):
    for part in name.split("."):
        row = row.get(part) if isinstance(row, dict) else None
    return row


def source_groups(traces, group_field=None):
    """Keep all context prefixes/rollouts of a source task in the same split."""
    fields = [group_field] if group_field else [
        "provenance.instance_id", "source_id", "provenance.trajectory_id", "sample_id", "id"]
    groups, used_fields = [], []
    for sample, trace in enumerate(traces):
        field = next((name for name in fields if _field(trace, name) is not None), None)
        if field is None and group_field:
            raise ValueError(f"trace {sample} is missing calibration group field {group_field}")
        value = _field(trace, field) if field else sample
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError("calibration source identity must be a string or integer")
        groups.append(json.dumps([field or "trace_index", value]))
        used_fields.append(field or "trace_index")
    return groups, used_fields


def reliability(chains, weights):
    """Compare like horizons, including EOS/output-limit-censored candidates."""
    buckets = {key: [] for key in ("5", "6", "7", "8-9", "10-14", "15")}
    for match, features, labels in chains:
        key = str(match) if match <= 7 or match == 15 else "8-9" if match < 10 else "10-14"
        logits = features @ weights
        conditional = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
        survival = conditional.cumprod()
        accepted = int(labels.sum())
        buckets[key].append((conditional[0], survival, accepted))
    result = {}
    for key, rows in buckets.items():
        if not rows:
            continue
        fifth = [(float(s[4]), float(a >= 5)) for _, s, a in rows if len(s) >= 5]
        result[key] = {
            "chains": len(rows), "chains_with_rejection": sum(a < len(s) for _, s, a in rows),
            "mean_observed_horizon": float(np.mean([len(s) for _, s, _ in rows])),
            "predicted_first": float(np.mean([p for p, _, _ in rows])),
            "observed_first": float(np.mean([a > 0 for _, _, a in rows])),
            "s5_chains": len(fifth),
            "predicted_s5": float(np.mean([p for p, _ in fifth])) if fifth else None,
            "observed_s5": float(np.mean([a for _, a in fifth])) if fifth else None,
            "predicted_expected_accept": float(np.mean([s.sum() for _, s, _ in rows])),
            "observed_mean_accept": float(np.mean([a for _, _, a in rows])),
        }
    return result


def fit_calibrator(traces, *, stride=1, ridge=1e-3, validation_fraction=0.2, seed=42,
                   max_iter=100, provenance=None, group_field=None):
    groups, used_fields = source_groups(traces, group_field)
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError("calibration requires at least two independent source groups for held-out validation")
    shuffled = torch.randperm(len(unique), generator=torch.Generator().manual_seed(seed)).tolist()
    size = max(1, min(len(unique) - 1, round(len(unique) * validation_fraction)))
    validation_groups = {unique[index] for index in shuffled[:size]}
    validation = {sample for sample, group in enumerate(groups) if group in validation_groups}
    splits = {name: {"x": [], "y": [], "chains": []} for name in ("training", "validation")}
    structures = [hashlib.sha256() for _ in traces]
    for sample, emitted, match, features, labels in replay_chains(traces, stride=stride):
        split = splits["validation" if sample in validation else "training"]
        split["x"].extend(features[:len(labels)])
        split["y"].extend(labels)
        split["chains"].append((match, features, labels))
        structures[sample].update(json.dumps([emitted, match, len(features), labels.tolist()]).encode())
    for split in splits.values():
        if not split["y"]:
            raise ValueError("both source splits need n-gram matches and observed conditional labels")
        split["x"] = torch.from_numpy(np.asarray(split["x"], dtype=np.float64))
        split["y"] = torch.tensor(split["y"], dtype=torch.float64)
    x, y = splits["training"]["x"], splits["training"]["y"]
    weights = torch.zeros(22, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ weights, y) + ridge * weights.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    w = weights.detach()

    def metrics(split):
        inputs, labels = split["x"], split["y"]
        predictions = (inputs @ w).sigmoid()
        return {"labels": labels.numel(), "accepted": int(labels.sum()),
                "log_loss": float(F.binary_cross_entropy(predictions, labels)),
                "brier": float((predictions - labels).square().mean()),
                "reliability": reliability(split["chains"], w.numpy())}

    return {"schema_version": 1, "kind": "hybrid-ngram-logistic",
            "rules": {"min_match": 5, "max_match": 15, "max_draft": 15, "copy_cap": 256},
            "coefficients": {"intercepts": w[:15].tolist(), "match": w[15:17].tolist(),
                             "agreement": float(w[17]), "full": w[18:20].tolist(), "copy": w[20:22].tolist()},
            "fit": {"ridge": ridge, "stride": stride, "seed": seed, "max_iter": max_iter,
                    "split_unit": "source_group", "group_field": group_field or "auto",
                    "group_fields_used": sorted(set(used_fields)), "source_groups": len(unique),
                    "training": metrics(splits["training"]), "validation": metrics(splits["validation"]),
                    "validation_source_groups": sorted(validation_groups),
                    "validation_trace_indices": sorted(validation),
                    "data_audit": {"traces": len(traces),
                                   "distinct_label_structures": len({v.hexdigest() for v in structures})}},
            "provenance": provenance or {}}


def run_calibration(spec, attempt):
    path = Path(spec.traces)
    data = path.read_bytes()
    traces = [json.loads(line) for line in data.splitlines() if line.strip()]
    for row in traces:
        if row.get("phase", "measure") != "measure":
            raise ValueError("warmup traces cannot be calibration data")
        if row.get("sampling", {}).get("temperature") != 0:
            raise ValueError("calibration requires trace-level temperature=0 sampling receipts")
    artifact = fit_calibrator(traces, stride=spec.stride, ridge=spec.ridge,
                              validation_fraction=spec.validation_fraction, seed=spec.seed,
                              max_iter=spec.max_iter, group_field=spec.group_field, provenance={**spec.provenance,
                              "traces_sha256": hashlib.sha256(data).hexdigest(), "temperature": 0})
    if path.read_bytes() != data:
        raise ValueError("calibration traces changed while fitting")
    from specforge.nsp.store import atomic_json

    artifact_path = Path(attempt) / "ngram-calibrator.json"
    atomic_json(artifact_path, artifact)
    result = {"schema_version": 1, "complete": True, "stages": {},
              "calibrator": str(artifact_path), "calibrator_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
              "fit": artifact["fit"]}
    atomic_json(Path(attempt) / "results.json", result)
    return result
