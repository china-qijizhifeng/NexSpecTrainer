"""Observe exact platform identities and verify the complete compressed receipts."""
import base64
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time


BASE = Path(__file__).resolve().parent
identities_path = Path(sys.argv[1])
identity = json.loads(identities_path.read_text())
IDS = identity["jobs"]
STARTS = {kind: identity["start_timestamp_ns"] for kind in IDS}
CLI = "/Users/shom/yicloud-skill/scripts/yicloud_api.py"
CREDENTIALS = "/Users/shom/Documents/base-remote-mac/yicloud-access-key.md"
TERMINAL = {"Succeeded", "Failed", "Stopped", "Cancelled", "Deleted"}
LOG_PAGE_LIMIT = 500
ENV = {key: value for key, value in os.environ.items()
       if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
combined = {kind: [] for kind in IDS}
seen = {kind: set() for kind in IDS}
last_status, collected = {}, False


def api(action, job, query=None):
    argv = ["python3", CLI, "job", "v1alpha1", action, "--query", "Project=fdj-infra", "--query", "JobId=" + job,
            "--credentials-file", CREDENTIALS]
    for key, value in (query or {}).items():
        argv.extend(["--query", key + "=" + str(value)])
    result = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
    if result.returncode:
        raise RuntimeError(action + " " + job + ": " + result.stderr[-1000:])
    response = json.loads(result.stdout)
    if response.get("Code") != 0:
        raise RuntimeError(action + " " + job + ": " + str(response)[:500])
    return response


def drain_logs(kind, job):
    all_items = []
    finish = time.time_ns()
    for page in range(256):
        response = api("GetLogs", job, dict(Start=STARTS[kind], End=finish, Limit=LOG_PAGE_LIMIT, Direction="forward"))
        items = sorted(response["Data"].get("Items", []), key=lambda item: int(item["Timestamp"]))
        fresh = []
        page_seen = set()
        for item in items:
            key = (item["Timestamp"], item["Line"])
            if key not in seen[kind] and key not in page_seen:
                page_seen.add(key)
                fresh.append(item)
        if fresh:
            lines = [item["Line"].split(" >> ", 1)[-1] for item in fresh]
            # A later API timeout must not discard pages whose cursor has advanced.
            mode = "a" if combined[kind] else "w"
            with (BASE / f"{kind}-combined.log").open(mode) as output:
                output.write("\n".join(lines) + "\n")
                output.flush()
                os.fsync(output.fileno())
            combined[kind].extend(lines)
            seen[kind].update(page_seen)
        all_items.extend(fresh)
        if items:
            # Keep the boundary timestamp inclusive and deduplicate its lines.
            STARTS[kind] = max(int(item["Timestamp"]) for item in items)
        if len(items) < LOG_PAGE_LIMIT:
            break
        if not fresh:
            raise RuntimeError("GetLogs pagination made no progress at timestamp " + str(STARTS[kind]))
    else:
        raise RuntimeError("GetLogs bounded pagination expired")
    return all_items


def collect(control_text):
    if "DENOVO_CTX8K_RECEIPTS_END" not in control_text:
        return False
    metadata_line = next((line.split("DENOVO_CTX8K_RECEIPTS_METADATA ", 1)[1] for line in control_text.splitlines()
                          if "DENOVO_CTX8K_RECEIPTS_METADATA " in line), None)
    if metadata_line is None:
        raise RuntimeError("archive metadata is missing")
    metadata = json.loads(metadata_line)
    if metadata["bytes"] > 2 * 1024 ** 3 or metadata["archive_bytes"] > 1024 ** 3:
        raise RuntimeError("archive exceeds reviewed 2 GiB expanded / 1 GiB compressed bounds")
    chunks, total = {}, None
    for line in control_text.splitlines():
        match = re.search(r"DENOVO_CTX8K_RECEIPT_CHUNK (\d+) (\d+) ([A-Za-z0-9+/=]+)", line)
        if match:
            index, count = int(match[1]), int(match[2])
            if total not in (None, count):
                raise RuntimeError("archive chunk count changed")
            total = count
            if index in chunks and chunks[index] != match[3]:
                raise RuntimeError("archive chunk has conflicting payloads")
            chunks[index] = match[3]
    if total is None or set(chunks) != set(range(total)):
        print("ARCHIVE_WAITING_FOR_CHUNKS", len(chunks), total, flush=True)
        return False
    raw = base64.b64decode("".join(chunks[index] for index in range(total)), validate=True)
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"] or len(raw) != metadata["archive_bytes"]:
        raise RuntimeError("compressed archive hash/length differs")
    output = BASE / "artifacts"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        if len(members) != metadata["files"] or sum(member.size for member in members) != metadata["bytes"]:
            raise RuntimeError("archive file count or uncompressed size differs")
        for member in members:
            target = output / member.name
            if not member.isfile() or not target.resolve().is_relative_to(output.resolve()):
                raise RuntimeError("unsafe archive member: " + member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    index = json.loads((output / "control/artifact-index.json").read_text())["files"]
    if set(index) | {"control/artifact-index.json"} != {member.name for member in members}:
        raise RuntimeError("per-file receipt inventory differs")
    for name, expected in index.items():
        content = (output / name).read_bytes()
        if len(content) != expected["bytes"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
            raise RuntimeError("per-file receipt differs: " + name)
    (BASE / "receipts.tar.gz").write_bytes(raw)
    (BASE / "transfer-receipt.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("RECEIPTS_COLLECTED", json.dumps(dict(metadata, per_file_sha256_verified=len(index))), flush=True)
    return True


for tick in range(980):
    refreshed = json.loads(identities_path.read_text())
    for kind, job in refreshed["jobs"].items():
        if kind in IDS:
            if IDS[kind] != job:
                raise RuntimeError("immutable platform identity changed: " + kind)
        else:
            IDS[kind] = job
            STARTS[kind] = refreshed["start_timestamp_ns"]
            combined[kind], seen[kind] = [], set()
    identity.update(refreshed, jobs=IDS)
    results, new_lines = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = {}
        for kind, job in list(IDS.items()):
            for action in ("GetJob", "ListJobReplicas"):
                pending[pool.submit(api, action, job)] = (kind, action)
            if kind != "gpu":
                pending[pool.submit(drain_logs, kind, job)] = (kind, "GetLogs")
        for future in concurrent.futures.as_completed(pending):
            kind, action = pending[future]
            try:
                value = future.result()
            except Exception as error:
                print("API_OBSERVATION_ERROR", kind, action, str(error), flush=True)
                continue
            if action == "GetLogs":
                lines = [item["Line"].split(" >> ", 1)[-1] for item in value]
                new_lines[kind] = lines
            else:
                results[kind, action] = value
                (BASE / f"{kind}-{action}.json").write_text(json.dumps(value, indent=2) + "\n")
    if "gpu" not in IDS:
        candidates = set()
        for line in new_lines.get("control", []):
            candidates.update(re.findall(r'"(?:JobId|job_id)"\s*:\s*"(j-\d+-\d+)"', line))
        candidates.difference_update(IDS.values())
        if len(candidates) > 1:
            raise RuntimeError("controller exposed multiple unbound GPU identities")
        if candidates:
            IDS["gpu"] = candidates.pop()
            STARTS["gpu"] = identity["start_timestamp_ns"]
            identity["jobs"] = IDS
            identities_path.write_text(json.dumps(identity, indent=2) + "\n")
            print("GPU_IDENTITY", IDS["gpu"], flush=True)
    markers = ("PREVIOUS_RUN_RELEASED", "SOURCE_RECEIPT", "LOCAL_VERIFIED_SKILL", "CPU_PREFLIGHT_PASSED", "FROZEN_INPUTS_VERIFIED", "Traceback",
               "RuntimeError", "AttributeError", "TypeError", "ValueError", "ERROR", "SERVER_READY", "NSP_STATUS",
               "WARMUP_PROGRESS", "REQUEST_PROGRESS", "COST_PROGRESS", "RUNTIME_PROGRESS", "ARTIFACT_STATUS", "CONFIG_VALID", "OBSERVER_FINISHED",
               "RECONCILIATION_TRANSPORT_RETRY", "DENOVO_CTX8K_RECEIPTS_METADATA", "REPEATABILITY_RESULT", "PROFILE_REQUEST_COMPLETE", "GPU_NATIVE_CONTRACT_PASSED")
    for kind, lines in new_lines.items():
        selected = [line for line in lines if any(marker in line for marker in markers)]
        if selected:
            print("NEW_" + kind.upper(), "\n".join(selected)[-16000:], flush=True)
    if not collected:
        collected = collect("\n".join(combined.get("control", [])))
    status = {}
    for kind, job in IDS.items():
        parent = results.get((kind, "GetJob"), {}).get("Data", {})
        replicas = results.get((kind, "ListJobReplicas"), {}).get("Data", {}).get("Items", [])
        status[kind] = dict(job_id=job, phase=parent.get("Phase"), replicas=[{key: row.get(key) for key in
            ("Name", "ReplicaIndex", "Phase", "NodeName", "EndTime")} for row in replicas])
    snapshot = dict(timestamp=time.time(), jobs=status, receipts_collected=collected)
    (BASE / "latest-status.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    if status != last_status:
        print("PLATFORM_STATUS", json.dumps(status), flush=True)
        last_status = status
    all_terminal = all(row["phase"] in TERMINAL and len(row["replicas"]) == 1 and
                       row["replicas"][0]["Phase"] in TERMINAL for row in status.values())
    if all_terminal and collected:
        for kind in IDS:
            for action in ("GetJob", "ListJobReplicas"):
                (BASE / f"{kind}-final-{action}.json").write_text(json.dumps(results[kind, action], indent=2) + "\n")
        print("MONITOR_COMPLETE", json.dumps(snapshot), flush=True)
        break
    time.sleep(30)
else:
    raise TimeoutError("bounded monitor expired; remote managed reconciliation may still be active")
