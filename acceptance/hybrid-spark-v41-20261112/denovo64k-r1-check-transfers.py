"""Verify every exact transfer Job, replica, and immutable file receipt."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time


base = Path(__file__).resolve().parent
jobs = json.loads((base / "denovo64k-r1-data-transfer-jobs.json").read_text())
for job in jobs:
    job["label"] = "data-transfer-" + str(job["part"]).zfill(2)
    job["expected_phase"] = "Stopped" if job["part"] < 2 else "Succeeded"
small = json.loads((base / "denovo64k-r1-small-data-transfer-jobs.json").read_text())
for job in small:
    job["label"] = "small-data-transfer-" + str(job["part"]).zfill(2)
    job["expected_phase"] = "Succeeded"
jobs += small
plan = json.loads((base / "denovo64k-r1-small-input-transfer-plan.json").read_text())
expected = {part["path"]: {key: part[key] for key in ("path", "bytes", "sha256")} for part in plan["parts"]}
env = {key: value for key, value in os.environ.items() if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}


def observe(pair):
    job, action = pair
    argv = ["python3", "/Users/shom/yicloud-skill/scripts/yicloud_api.py", "job", "v1alpha1", action,
            "--query", "Project=fdj-infra", "--query", "JobId=" + job["job_id"],
            "--credentials-file", "/Users/shom/Documents/base-remote-mac/yicloud-access-key.md"]
    if action == "GetLogs":
        for key, value in dict(Start=job["start_timestamp_ns"], End=time.time_ns(), Limit=4000, Direction="forward").items():
            argv += ["--query", str(key) + "=" + str(value)]
    result = subprocess.run(argv, env=env, text=True, capture_output=True, check=True, timeout=55)
    value = json.loads(result.stdout)
    assert value["Code"] == 0
    (base / ("denovo64k-r1-" + job["label"] + "-" + action + ".json")).write_text(json.dumps(value, indent=2) + "\n")
    return job["job_id"], action, value


previous = None
for tick in range(40):
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        responses = list(pool.map(observe, [(job, action) for job in jobs for action in ("GetJob", "ListJobReplicas", "GetLogs")]))
    observations = {(job, action): value for job, action, value in responses}
    summary, complete = [], True
    for job in jobs:
        key = job["job_id"]
        parent = observations[key, "GetJob"]["Data"]
        assert parent["Name"] == job["name"] and parent["JobId"] == key
        replicas = observations[key, "ListJobReplicas"]["Data"]
        receipt = None
        for item in observations[key, "GetLogs"]["Data"].get("Items", []):
            if "TRANSFER_PART_RECEIPT " in item["Line"]:
                value = json.loads(item["Line"].split("TRANSFER_PART_RECEIPT ", 1)[1])
                assert value == expected[value["path"]], value
                assert receipt in (None, value)
                receipt = value
        if parent["Phase"] in {"Failed", "Cancelled", "Deleted"}:
            raise RuntimeError("unexpected terminal transfer state: " + key + " " + parent["Phase"])
        if job["expected_phase"] == "Stopped":
            done = parent["Phase"] == "Stopped" and replicas["Items"] == [] and replicas["Total"] == 0
        else:
            done = parent["Phase"] == "Succeeded" and len(replicas["Items"]) == 1 and replicas["Total"] == 1 and \
                   replicas["Items"][0]["Phase"] == "Succeeded" and receipt is not None
        complete &= done
        summary.append(dict(job_id=key, label=job["label"], phase=parent["Phase"],
            replicas=[{key: row.get(key) for key in ("Name", "Phase", "ReplicaIndex", "NodeName", "EndTime")} for row in replicas["Items"]],
            receipt=receipt, verified=done))
        if done:
            for action in ("GetJob", "ListJobReplicas"):
                (base / ("denovo64k-r1-" + job["label"] + "-final-" + action + ".json")).write_text(
                    json.dumps(observations[key, action], indent=2) + "\n")
    (base / "denovo64k-r1-transfers-latest.json").write_text(json.dumps(summary, indent=2) + "\n")
    compact = [{key: row[key] for key in ("job_id", "label", "phase", "verified")} for row in summary]
    if compact != previous:
        print("TRANSFER_STATUS", json.dumps(compact), flush=True)
        previous = compact
    if complete:
        (base / "denovo64k-r1-transfers-verified.json").write_text(json.dumps(dict(
            archive_sha256=plan["archive_sha256"], input_files=plan["frozen_files"], jobs=summary), indent=2) + "\n")
        print("TRANSFERS_VERIFIED", len(summary), "jobs; 9 matching file receipts", flush=True)
        break
    time.sleep(20)
else:
    raise TimeoutError("transfer observation timeout; do not resubmit without audit")
