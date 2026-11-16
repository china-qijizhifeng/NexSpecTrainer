"""Recover only the existing control logs; persist every page before advancing."""
import base64
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time


BASE = Path(__file__).resolve().parent
PREFIX = "denovo-ctx8k-r1"
IDENTITY = json.loads((BASE / (PREFIX + "-identities.json")).read_text())
CLI = "/Users/shom/yicloud-skill/scripts/yicloud_api.py"
CREDENTIALS = "/Users/shom/Documents/base-remote-mac/yicloud-access-key.md"
ENV = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
RAW = BASE / (PREFIX + "-control-recovered-items.jsonl")
CURSOR = BASE / (PREFIX + "-recovery-cursor.json")


def api(action, job_id, query=None):
    argv = ["python3", CLI, "job", "v1alpha1", action, "--timeout", "35", "--query", "Project=fdj-infra",
            "--query", "JobId=" + job_id, "--credentials-file", CREDENTIALS]
    for key, value in (query or {}).items():
        argv.extend(["--query", str(key) + "=" + str(value)])
    result = subprocess.run(argv, capture_output=True, text=True, env=ENV, timeout=45)
    if result.returncode:
        raise RuntimeError(action + " " + job_id + ": " + result.stderr[-1000:])
    value = json.loads(result.stdout)
    if value.get("Code") != 0:
        raise RuntimeError(action + " failed: " + str(value)[:1000])
    return value


items = []
if RAW.exists():
    items = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
seen = {(item["Timestamp"], item["Line"]) for item in items}
cursor = int(IDENTITY["start_timestamp_ns"])
if CURSOR.exists():
    cursor = int(json.loads(CURSOR.read_text())["cursor"])
finish = time.time_ns()
for page in range(96):
    for attempt in range(6):
        try:
            response = api("GetLogs", IDENTITY["jobs"]["control"],
                           dict(Start=cursor, End=finish, Limit=500, Direction="forward"))
            break
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print("LOG_PAGE_RETRY", page, attempt + 1, cursor, str(error)[:250], flush=True)
            if attempt == 5:
                raise
            time.sleep(3)
    page_items = sorted(response["Data"].get("Items", []), key=lambda row: int(row["Timestamp"]))
    fresh = [row for row in page_items if (row["Timestamp"], row["Line"]) not in seen]
    with RAW.open("a") as output:
        for row in fresh:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())
    items.extend(fresh)
    seen.update((row["Timestamp"], row["Line"]) for row in fresh)
    if page_items:
        cursor = max(int(row["Timestamp"]) for row in page_items)
    CURSOR.write_text(json.dumps(dict(cursor=cursor, end=finish, unique_items=len(items), last_page=page)) + "\n")
    print("LOG_PAGE_SAVED", page, "rows", len(page_items), "new", len(fresh), "total", len(items), flush=True)
    if len(page_items) < 500:
        break
    if not fresh:
        raise RuntimeError("inclusive log pagination stopped progressing")
else:
    raise RuntimeError("log recovery exceeded 96 pages")

items.sort(key=lambda row: int(row["Timestamp"]))
lines = [row["Line"].split(" >> ", 1)[-1] for row in items]
text = "\n".join(lines) + "\n"
recovered_log = BASE / (PREFIX + "-control-recovered.log")
recovered_log.write_text(text)
metadata_lines = [line.split("DENOVO_CTX8K_RECEIPTS_METADATA ", 1)[1] for line in lines
                  if "DENOVO_CTX8K_RECEIPTS_METADATA " in line]
assert len(metadata_lines) == 1, ("metadata count", len(metadata_lines))
assert "DENOVO_CTX8K_RECEIPTS_END" in text
metadata = json.loads(metadata_lines[0])
assert metadata["bytes"] <= 2 * 1024 ** 3 and metadata["archive_bytes"] <= 1024 ** 3
chunks, total = {}, None
for line in lines:
    match = re.search(r"DENOVO_CTX8K_RECEIPT_CHUNK (\d+) (\d+) ([A-Za-z0-9+/=]+)", line)
    if match:
        index, count = int(match[1]), int(match[2])
        assert total in (None, count)
        total = count
        assert index not in chunks or chunks[index] == match[3]
        chunks[index] = match[3]
assert total is not None and set(chunks) == set(range(total)), (len(chunks), total)
raw = base64.b64decode("".join(chunks[i] for i in range(total)), validate=True)
assert len(raw) == metadata["archive_bytes"] and hashlib.sha256(raw).hexdigest() == metadata["sha256"]
artifact_root = BASE / (PREFIX + "-artifacts")
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
    members = archive.getmembers()
    assert len(members) == metadata["files"] and sum(member.size for member in members) == metadata["bytes"]
    for member in members:
        destination = artifact_root / member.name
        assert member.isfile() and destination.resolve().is_relative_to(artifact_root.resolve()), member.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.extractfile(member).read())
index = json.loads((artifact_root / "control/artifact-index.json").read_text())["files"]
assert set(index) | {"control/artifact-index.json"} == {member.name for member in members}
for name, expected in index.items():
    content = (artifact_root / name).read_bytes()
    assert len(content) == expected["bytes"] and hashlib.sha256(content).hexdigest() == expected["sha256"], name
(BASE / (PREFIX + "-receipts.tar.gz")).write_bytes(raw)
(BASE / (PREFIX + "-transfer-receipt.json")).write_text(json.dumps(metadata, indent=2) + "\n")

status = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    pending = {pool.submit(api, action, job_id): (kind, job_id, action)
               for kind, job_id in IDENTITY["jobs"].items() for action in ("GetJob", "ListJobReplicas")}
    results = {}
    for future in concurrent.futures.as_completed(pending):
        kind, job_id, action = pending[future]
        value = future.result()
        results[kind, action] = value
        (BASE / (PREFIX + "-" + kind + "-final-" + action + ".json")).write_text(json.dumps(value, indent=2) + "\n")
for kind, job_id in IDENTITY["jobs"].items():
    parent = results[kind, "GetJob"]["Data"]
    replica_data = results[kind, "ListJobReplicas"]["Data"]
    rows = replica_data["Items"]
    terminal = {"Succeeded", "Failed", "Stopped", "Cancelled", "Deleted"}
    assert parent["JobId"] == job_id and parent["Phase"] in terminal
    assert replica_data["Total"] == 1 and len(rows) == 1 and rows[0]["Phase"] in terminal
    status[kind] = dict(job_id=job_id, phase=parent["Phase"], replicas=[{key: row.get(key) for key in
        ("Name", "ReplicaIndex", "Phase", "NodeName", "EndTime")} for row in rows])
snapshot = dict(timestamp=time.time(), jobs=status, receipts_collected=True,
    receipt_recovery=dict(script=Path(__file__).name, raw_log_items=RAW.name, recovered_log=recovered_log.name,
        original_failed_log=PREFIX + "-control-combined.log", limit=500, pages_persisted=True,
        unique_items=len(items), chunks=total, per_file_sha256_verified=len(index)))
(BASE / (PREFIX + "-latest-status.json")).write_text(json.dumps(snapshot, indent=2) + "\n")
print("RECOVERY_COMPLETE", json.dumps(dict(metadata, per_file_sha256_verified=len(index), jobs=status)), flush=True)
