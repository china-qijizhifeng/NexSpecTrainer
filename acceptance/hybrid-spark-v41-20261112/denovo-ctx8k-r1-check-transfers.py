"""Observe the exact source/data transfer jobs and verify all file receipts."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import time


base = Path(__file__).resolve().parent
jobs = []
for group in ("data", "source"):
    for job in json.loads((base / ("denovo-ctx8k-r1-" + group + "-transfer-jobs.json")).read_text()):
        job["label"] = group + "-transfer-" + str(job["part"]).zfill(3)
        jobs.append(job)
env = {key: value for key, value in os.environ.items() if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
observations = {}
finished = set()


def observe(pair):
    job, action = pair
    argv = ["python3", "/Users/shom/yicloud-skill/scripts/yicloud_api.py", "job", "v1alpha1", action,
            "--query", "Project=fdj-infra", "--query", "JobId=" + job["job_id"],
            "--credentials-file", "/Users/shom/Documents/base-remote-mac/yicloud-access-key.md"]
    if action == "GetLogs":
        for key, value in dict(Start=job["start_timestamp_ns"], End=time.time_ns(), Limit=4000, Direction="forward").items():
            argv += ["--query", str(key) + "=" + str(value)]
    result = subprocess.run(argv, env=env, text=True, capture_output=True, check=True, timeout=55)
    response = json.loads(result.stdout)
    assert response["Code"] == 0
    (base / ("denovo-ctx8k-r1-" + job["label"] + "-" + action + ".json")).write_text(json.dumps(response, indent=2) + "\n")
    return job["job_id"], action, response


previous = None
for tick in range(50):
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        pending = [pool.submit(observe, (job, action)) for job in jobs if job["job_id"] not in finished
                   for action in ("GetJob", "ListJobReplicas", "GetLogs")]
        for future in concurrent.futures.as_completed(pending):
            try:
                job_id, action, response = future.result()
                observations[job_id, action] = response
            except Exception as error:
                print("TRANSFER_API_OBSERVATION_ERROR", str(error), flush=True)
    summary = []
    for job in jobs:
        key = job["job_id"]
        parent = observations.get((key, "GetJob"), {}).get("Data", {})
        replicas = observations.get((key, "ListJobReplicas"), {}).get("Data", {})
        if parent:
            assert parent["Name"] == job["name"] and parent["JobId"] == key
        receipt = None
        for item in observations.get((key, "GetLogs"), {}).get("Data", {}).get("Items", []):
            if "TRANSFER_PART_RECEIPT " in item["Line"]:
                value = json.loads(item["Line"].split("TRANSFER_PART_RECEIPT ", 1)[1])
                assert value == job["expected_receipt"], value
                assert receipt in (None, value)
                receipt = value
        if parent.get("Phase") in {"Failed", "Stopped", "Cancelled", "Deleted"}:
            raise RuntimeError("unexpected terminal transfer state: " + key + " " + parent["Phase"])
        done = parent.get("Phase") == "Succeeded" and replicas.get("Total") == 1 and \
            len(replicas.get("Items", [])) == 1 and replicas["Items"][0]["Phase"] == "Succeeded" and receipt is not None
        if done:
            finished.add(key)
            for action in ("GetJob", "ListJobReplicas"):
                (base / ("denovo-ctx8k-r1-" + job["label"] + "-final-" + action + ".json")).write_text(
                    json.dumps(observations[key, action], indent=2) + "\n")
        summary.append(dict(job_id=key, label=job["label"], phase=parent.get("Phase"), verified=done,
            replicas=[{key: row.get(key) for key in ("Name", "Phase", "ReplicaIndex", "NodeName", "EndTime")}
                      for row in replicas.get("Items", [])], receipt=receipt))
    (base / "denovo-ctx8k-r1-transfers-latest.json").write_text(json.dumps(summary, indent=2) + "\n")
    compact = dict(verified=len(finished), expected=len(jobs), phases={phase: sum(row["phase"] == phase for row in summary)
                    for phase in sorted({row["phase"] for row in summary if row["phase"] is not None})})
    if compact != previous:
        print("TRANSFER_STATUS", json.dumps(compact), flush=True)
        previous = compact
    if len(finished) == len(jobs):
        data = json.loads((base / "denovo-ctx8k-r1-input-transfer-plan.json").read_text())
        source = json.loads((base / "denovo-ctx8k-r1-source-transfer-plan.json").read_text())
        (base / "denovo-ctx8k-r1-transfers-verified.json").write_text(json.dumps(dict(
            data_archive_sha256=data["archive_sha256"], source_bundle_sha256=source["sha256"],
            input_files=data["frozen_files"], jobs=summary, all_jobs_terminal=True), indent=2) + "\n")
        print("TRANSFERS_VERIFIED", len(jobs), "jobs with matching bytes/SHA and terminal parent+replica", flush=True)
        break
    time.sleep(20)
else:
    raise TimeoutError("transfer observation timeout; do not resubmit without audit")
