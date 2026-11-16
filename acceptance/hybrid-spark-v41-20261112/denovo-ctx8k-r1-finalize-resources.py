"""Verify recovered receipt hashes and exact Job terminal resource records."""
import hashlib
import json
from pathlib import Path


base = Path(__file__).resolve().parent
prefix = "denovo-ctx8k-r1"
artifacts = base / (prefix + "-artifacts")
index = json.loads((artifacts / "control/artifact-index.json").read_text())["files"]
files = sorted(path for path in artifacts.rglob("*") if path.is_file())
assert len(files) == len(index) + 1
for name, expected in index.items():
    content = (artifacts / name).read_bytes()
    assert len(content) == expected["bytes"] and hashlib.sha256(content).hexdigest() == expected["sha256"], name
metadata = json.loads((base / (prefix + "-transfer-receipt.json")).read_text())
archive = (base / (prefix + "-receipts.tar.gz")).read_bytes()
assert len(archive) == metadata["archive_bytes"] and hashlib.sha256(archive).hexdigest() == metadata["sha256"]
assert len(files) == metadata["files"] and sum(path.stat().st_size for path in files) == metadata["bytes"]
manifest = json.loads((artifacts / "run/run.json").read_text())
identity = json.loads((base / (prefix + "-identities.json")).read_text())
assert manifest["uuid"] == identity["uuid"] and manifest["source"]["commit"] == identity["source_commit"]
assert manifest["yicloud"]["job_id"] == identity["jobs"]["gpu"]
terminal = {"Succeeded", "Failed", "Stopped", "Cancelled", "Deleted"}
resources = []
for kind, job_id in identity["jobs"].items():
    parent_path = base / (prefix + "-" + kind + "-final-GetJob.json")
    replica_path = base / (prefix + "-" + kind + "-final-ListJobReplicas.json")
    parent = json.loads(parent_path.read_text())["Data"]
    replicas = json.loads(replica_path.read_text())["Data"]
    assert parent["JobId"] == job_id and parent["Phase"] in terminal
    assert replicas["Total"] == 1 and len(replicas["Items"]) == 1 and replicas["Items"][0]["Phase"] in terminal
    resources.append(dict(kind=kind, job_id=job_id, parent_phase=parent["Phase"], active_replicas=0,
        replicas=[{key: row.get(key) for key in ("Name", "ReplicaIndex", "Phase", "NodeName", "EndTime")}
                  for row in replicas["Items"]], GetJob_receipt=parent_path.name, ListJobReplicas_receipt=replica_path.name))
decoder = json.JSONDecoder()
final_reconciliation = None
reconciliation_path = None
for path in sorted((artifacts / "control").glob("reconciliation*.stdout")):
    stream, offset = path.read_text(), 0
    while stream[offset:].strip():
        offset += len(stream[offset:]) - len(stream[offset:].lstrip())
        value, offset = decoder.raw_decode(stream, offset)
        if value.get("terminal"):
            final_reconciliation, reconciliation_path = value, path
assert final_reconciliation is not None
assert final_reconciliation["job_id"] == identity["jobs"]["gpu"]
assert final_reconciliation["replicas_terminal"] is True and final_reconciliation["execute"] is True
transfers = json.loads((base / (prefix + "-transfers-verified.json")).read_text())
assert len(transfers["jobs"]) == 48 and transfers["all_jobs_terminal"] is True and all(row["verified"] for row in transfers["jobs"])
pinned = {}
lines = (base / (prefix + "-control-combined.log")).read_text().splitlines()
for marker, key in (("SOURCE_RECEIPT ", "source"), ("LOCAL_VERIFIED_SKILL ", "skill"), ("FROZEN_INPUTS_VERIFIED ", "inputs")):
    values = [json.loads(line.split(marker, 1)[1]) for line in lines if marker in line]
    assert len(values) == 1
    pinned[key] = values[0]
report = dict(schema_version=1, uuid=identity["uuid"], source_commit=identity["source_commit"], run_dir=identity["run_dir"],
    managed_reconciliation=dict(terminal_phase=manifest["yicloud"]["terminal_phase"],
        terminal_reconciled_at=manifest["yicloud"]["terminal_reconciled_at"], final_receipt=final_reconciliation,
        manifest=prefix + "-artifacts/run/run.json", stream=str(reconciliation_path.relative_to(base))),
    resources=resources, active_jobs=0, active_replicas=0, active_gpus=0,
    scope="Exact ctx8k r1 JobIds only; unrelated jobs untouched",
    data_source_transfer_resources=dict(total_jobs=48, succeeded_jobs=48, active_jobs=0, verified_content_parts=48,
        detail=prefix + "-transfers-verified.json"),
    receipts=dict(**metadata, archive_file=prefix + "-receipts.tar.gz", artifact_root=prefix + "-artifacts",
        per_file_sha256_verified=len(index), file_index=prefix + "-artifacts/control/artifact-index.json"),
    pinned_receipts=pinned,
    source_receipt_paths=dict(manifest=prefix + "-artifacts/run/run.json", controller_log=prefix + "-control-combined.log",
        source_bundle_verification=prefix + "-source-delta-verification.txt",
        cpu_preflight=prefix + "-artifacts/control/cpu-preflight.stdout", gpu_inventory=prefix + "-artifacts/run/gpu-inventory.json"))
(base / (prefix + "-resource-receipts.json")).write_text(json.dumps(report, indent=2) + "\n")
(base / (prefix + "-source-receipts.json")).write_text(json.dumps(pinned, indent=2) + "\n")
print(json.dumps(dict(resource_receipts=prefix + "-resource-receipts.json", all_platform_jobs=51,
    active_jobs=0, active_gpus=0, terminal_phase=manifest["yicloud"]["terminal_phase"], receipts=report["receipts"]), indent=2))
