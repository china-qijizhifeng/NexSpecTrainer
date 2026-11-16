"""Read the compact, read-only CPU analysis job's current output."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "live-readout-r2")
JOB = json.loads((HERE / "created.json").read_text())["Data"]["JobId"]
START = json.loads((HERE / "start.json").read_text())["start_timestamp_ns"]
ENV = {key: value for key, value in os.environ.items()
       if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}


def call(action):
    argv = ["python3", "/Users/shom/yicloud-skill/scripts/yicloud_api.py", "job", "v1alpha1", action,
            "--query", "Project=fdj-infra", "--query", "JobId=" + JOB,
            "--credentials-file", "/Users/shom/Documents/base-remote-mac/yicloud-access-key.md"]
    if action == "GetLogs":
        for key, value in dict(Start=START, End=time.time_ns(), Direction="forward", Limit=500).items():
            argv.extend(["--query", key + "=" + str(value)])
    response = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
    assert response.returncode == 0, response.stderr
    data = json.loads(response.stdout)
    assert data["Code"] == 0
    (HERE / (action + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    return action, data


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    replies = dict(pool.map(call, ["GetJob", "ListJobReplicas", "GetLogs"]))
lines = [row["Line"].split(" >> ", 1)[-1] for row in replies["GetLogs"]["Data"].get("Items", [])]
(HERE / "combined.log").write_text("\n".join(lines) + "\n")
print("READOUT_PHASE", replies["GetJob"]["Data"]["Phase"])
analyses = [json.loads(line.split("LIVE_MEASURED_ANALYSIS ", 1)[1]) for line in lines if "LIVE_MEASURED_ANALYSIS " in line]
if analyses:
    latest = analyses[-1]
    (HERE / "latest-analysis.json").write_text(json.dumps(latest, indent=2) + "\n")
    print("LIVE_ANALYSIS", json.dumps(latest))
else:
    print("READOUT_LOGS", "\n".join(lines)[-3500:])
if "LIVE_ANALYSIS_ERROR" in lines:
    print("READOUT_HAS_ERRORS", "\n".join(lines[-10:])[-2500:])
