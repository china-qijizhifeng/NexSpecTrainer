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
    assert job["Phase"] == "Succeeded"
    assert all(replica["Phase"] == "Succeeded" for replica in replicas["Items"])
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
native = read(full / "actual-native-load-check.json")
assert native["initialized"] and native["probes"] == 16
summary = read(full / "summary.json")
assert summary["state"] == "completed" and summary["cost_cells"] == 432
assert summary["native_load_checked"] and summary["costs_reused"]
assert summary["actual_source_commit"] == prepared["source_commit"]
assert summary["table_sha256"] == prepared["measured_table_sha256"]
actual = summary["actual_av"]
assert actual["requests"] == 9 and not actual["simulation"] and not actual["forced_budget"]
assert len(actual["observed_budgets"]) >= 2 and min(actual["observed_budgets"]) < 15
assert not summary["numerical_equivalence_tested"] and not summary["baseline_speedup_measured"]
origin = read(full / "resumed-cost-provenance.json")
assert origin["cells"] == origin["raw_requests_rechecked"] == 432
assert origin["source_commit"] == "3d5df4a47b2fc9dbc3eb62602301faea5fa9a0cb"
assert origin["steady_steps"] == 50544 and not origin["refitted"] and not origin["resampled"]
startup = read(full / "actual-av/adaptive-startup.json")
assert not startup["forced_fraction_endpoint_command_sent"] and startup["native_initial_records"] == 0
controls = [json.loads(line) for line in (full / "actual-av/control-updates.jsonl").read_text().splitlines()]
assert controls and all(row["requested"] == {"dspark_clear_info_records": True} for row in controls)
assert read(full / "runtime-identity.json")["image_check"] == "matched"
assert read(full / "actual-av/runtime-config-check.json")["state"] == "resolved_server_config_matches"
tables = sorted((full / "tables").glob("*.json"))
assert len(tables) == 10
receipt = dict(
    verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_commit=prepared["source_commit"], managed_uuid=manifest["uuid"],
    run_dir=prepared["run_dir"], jobs=jobs, all_terminal=True,
    managed_terminal_reconciled_at=manifest["yicloud"]["terminal_reconciled_at"],
    archive=transport, per_file_sha256_verified=len(index),
    cost_cells=fit["cells"], cost_collection_completed=True, costs_reused=True,
    measured_cost_source_commit=origin["source_commit"], measured_cost_dir=origin["source_directory"],
    native_load_checked=True, actual_av_completed=True, actual_av_requests=actual["requests"],
    actual_av=actual,
    measured_table_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in tables},
    numerical_equivalence_tested=False, baseline_speedup_measured=False,
)
(HERE / "resource-receipts.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
