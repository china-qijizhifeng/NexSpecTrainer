"""Verify immutable job identities, completed nsp passes and recovered hashes."""
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


ids = read(HERE / "identities.json")["jobs"]
assert set(ids) == {"control", "observer", "gpu"}
jobs = {}
for kind, identity in ids.items():
    job = read(HERE / f"{kind}-final-GetJob.json")
    replicas = read(HERE / f"{kind}-final-ListJobReplicas.json")
    assert job["Code"] == replicas["Code"] == 0
    job, replicas = job["Data"], replicas["Data"]
    assert job["JobId"] == identity and job["Project"] == "fdj-infra"
    assert job["Phase"] in {"Succeeded", "Failed"}
    assert replicas["Total"] == len(replicas["Items"]) == 1
    assert replicas["Items"][0]["Phase"] == job["Phase"]
    jobs[kind] = dict(job_id=identity, name=job["Name"], phase=job["Phase"], replica_phases=[job["Phase"]])
manifest = read(HERE / "artifacts/run/run.json")
prepared = read(HERE / "preparation.json")
assert manifest["source"]["commit"] == prepared["source_commit"]
assert manifest["yicloud"]["job_id"] == ids["gpu"]
assert manifest["yicloud"]["terminal_phase"] == jobs["gpu"]["phase"]
assert manifest["yicloud"]["terminal_reconciled_at"]
transport = read(HERE / "transfer-receipt.json")
raw = (HERE / "receipts.tar.gz").read_bytes()
assert len(raw) == transport["archive_bytes"]
assert hashlib.sha256(raw).hexdigest() == transport["sha256"]
index = read(HERE / "artifacts/control/artifact-index.json")["files"]
assert len(index) + 1 == transport["files"]
for name, expected in index.items():
    raw = (HERE / "artifacts" / name).read_bytes()
    assert len(raw) == expected["bytes"] and hashlib.sha256(raw).hexdigest() == expected["sha256"], name
full = HERE / "artifacts/run/full-model"
summary = read(full / "summary.json")
assert summary["state"] == "completed" and len(summary["completed"]) == 9
assert summary["completed"] == summary["server_order"]
assert summary["measured_requests"] == 1089 and not summary["numerical_equivalence_tested"]
for label in summary["completed"]:
    for phase in ("warmup", "measured"):
        result = read(full / label / phase / "result.json")
        status = read(full / label / "nsp/runs" / result["run_id"] / "attempts/0001/status.json")
        assert status["state"] == "succeeded" and status["exit_code"] == 0
        assert result["result"]["complete"] and result["result"]["stages"]["serving"]["complete"]
postprocessing = dict(state="completed_in_worker")
if any(job["phase"] == "Failed" for job in jobs.values()):
    # The source was frozen before the static DSPARK histogram omission was
    # found. Preserve the platform failure and recover only its CPU analysis.
    assert jobs["gpu"]["phase"] == "Failed"
    assert jobs["control"]["phase"] in {"Succeeded", "Failed"}
    assert jobs["observer"]["phase"] == "Succeeded"
    log = (HERE / "artifacts/run/logs/replica-0.log").read_text()
    tail = log.rsplit("Traceback (most recent call last):", 1)[-1]
    assert 'analyze_benchmark.py' in tail and 'assert sum(hist) == verify' in tail
    assert tail.rstrip().endswith("AssertionError")
    assert 'THROUGHPUT_PASS_COMPLETE dspark-3 measured' in log
    repair = read(HERE / "analysis-repair.json")
    corrected = HERE.parent / "calibrated-throughput/analyze_benchmark.py"
    assert hashlib.sha256(corrected.read_bytes()).hexdigest() == repair["corrected_analysis_sha256"]
    analysis = read(HERE / "analysis.json")
    assert analysis["state"] == "completed" and analysis["completed"] == summary["completed"]
    postprocessing = dict(state="recovered_on_cpu", reason=repair["reason"],
        corrected_analysis_sha256=repair["corrected_analysis_sha256"], frozen_gpu_source_unchanged=True,
        platform_failure_preserved=True, completed_nsp_evaluations=18)
experiment = read(full / "experiment.json")
assert len(experiment["heldout_sample_ids"]) == 29
assert experiment["source_commit"] == prepared["source_commit"]
for path, expected in prepared["pinned_artifacts"].items():
    mapping = {"new-ngram-calibrator.json": "new-calibrator.json",
               "old-ngram-calibrator.json": "old-calibrator.json", "measured-sps-bs1.json": "measured-sps-bs1.json"}
    assert hashlib.sha256((full / mapping[path]).read_bytes()).hexdigest() == expected
readout_jobs = {}
for name in ("live-readout", "live-readout-r2"):
    directory = HERE / name
    identity = read(directory / "created.json")["Data"]["JobId"]
    job = read(directory / "GetJob.json")["Data"]
    replicas = read(directory / "ListJobReplicas.json")["Data"]
    assert job["JobId"] == identity and job["Project"] == "fdj-infra"
    assert job["Phase"] == "Succeeded"
    assert replicas["Total"] == len(replicas["Items"]) == 1
    assert replicas["Items"][0]["Phase"] == "Succeeded"
    readout_jobs[name] = dict(job_id=identity, phase=job["Phase"], replica_phases=["Succeeded"])
receipt = dict(verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_commit=prepared["source_commit"], managed_uuid=manifest["uuid"], run_dir=prepared["run_dir"],
    jobs=jobs, readout_jobs=readout_jobs, all_terminal=True,
    managed_terminal_reconciled_at=manifest["yicloud"]["terminal_reconciled_at"],
    measurement_state="completed", postprocessing=postprocessing,
    archive=transport, per_file_sha256_verified=len(index), measured_requests=1089,
    measured_passes=9, repeats_per_variant=3, heldout_prefixes=29,
    pinned_artifacts=prepared["pinned_artifacts"], numerical_equivalence_tested=False)
(HERE / "resource-receipts.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
