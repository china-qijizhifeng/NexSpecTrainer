"""Verify recovered receipts and terminal platform evidence without API writes."""
import datetime
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TERMINAL = {"Succeeded", "Failed", "Stopped", "Cancelled", "Deleted"}


def read(path):
    return json.loads(Path(path).read_text())


identities = read(HERE / "identities.json")["jobs"]
assert set(identities) == {"control", "observer", "gpu"}
jobs = {}
for kind, identity in identities.items():
    job = read(HERE / f"{kind}-final-GetJob.json")
    replicas = read(HERE / f"{kind}-final-ListJobReplicas.json")
    assert job["Code"] == replicas["Code"] == 0
    job, replicas = job["Data"], replicas["Data"]
    assert job["JobId"] == identity and job["Project"] == "fdj-infra"
    expected = sum(int(task["Replicas"]) for task in job["TaskSpecs"].values())
    assert len(replicas["Items"]) == replicas["Total"] == expected == 1
    assert job["Phase"] in TERMINAL
    assert all(replica["Phase"] in TERMINAL for replica in replicas["Items"])
    jobs[kind] = dict(job_id=identity, name=job["Name"], phase=job["Phase"],
                      replica_phases=[row["Phase"] for row in replicas["Items"]])

manifest = read(HERE / "artifacts/run/run.json")
prepared = read(HERE / "preparation.json")
assert manifest["source"]["commit"] == prepared["source_commit"]
assert manifest["yicloud"]["job_id"] == identities["gpu"]
assert manifest["yicloud"]["terminal_phase"] == jobs["gpu"]["phase"]
assert manifest["yicloud"]["terminal_reconciled_at"]
transport = read(HERE / "transfer-receipt.json")
archive = (HERE / "receipts.tar.gz").read_bytes()
assert len(archive) == transport["archive_bytes"]
assert hashlib.sha256(archive).hexdigest() == transport["sha256"]
index = read(HERE / "artifacts/control/artifact-index.json")["files"]
assert len(index) + 1 == transport["files"]
for name, expected in index.items():
    raw = (HERE / "artifacts" / name).read_bytes()
    assert len(raw) == expected["bytes"]
    assert hashlib.sha256(raw).hexdigest() == expected["sha256"], name

full = HERE / "artifacts/run/full-model"
fit = read(full / "fit.json")
assert fit["cells"] == 432
native = read(full / "native-load-check.json")
assert native["initialized"] and native["probes"] == 16
assert not (full / "summary.json").exists()
assert not (full / "actual-av-validation.json").exists()
runtime = (HERE / "artifacts/run/logs/replica-0.log").read_text()
assert "400 Client Error" in runtime
assert "dspark_force_budget_frac=None" in runtime
tables = sorted((full / "tables").glob("*.json"))
assert len(tables) == 10
receipt = dict(
    verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_commit=prepared["source_commit"], managed_uuid=manifest["uuid"],
    run_dir=prepared["run_dir"], jobs=jobs, all_terminal=True,
    managed_terminal_reconciled_at=manifest["yicloud"]["terminal_reconciled_at"],
    archive=transport, per_file_sha256_verified=len(index),
    cost_cells=fit["cells"], cost_collection_completed=True,
    native_load_checked=True, actual_av_completed=False, actual_av_requests=0,
    failure_stage="actual AV control reset rejected HTTP null; before warmup or measured requests",
    measured_table_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in tables},
    numerical_equivalence_tested=False, baseline_speedup_measured=False,
)
(HERE / "resource-receipts.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
