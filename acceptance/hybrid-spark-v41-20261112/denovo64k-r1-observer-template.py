"""Read shared DeNovo 64K run progress without changing source or jobs."""
import hashlib
import json
from pathlib import Path
import sys
import time


run = Path(sys.argv[1])
positions, seen = {}, {}
for tick in range(1440):
    for path in sorted(run.glob("**/server.log")):
        raw = path.read_text(errors="replace")
        offset = positions.get(str(path), 0)
        if len(raw) <= offset:
            continue
        positions[str(path)] = len(raw)
        lines, warmup = [], []
        for line in raw[offset:].splitlines():
            if any(marker in line for marker in ("DeepGEMM warmup:", "[AutoTuner]: Tuning", "TensorRT-LLM][INFO]")) and \
               not any(marker in line for marker in ("ERROR", "Exception", "Traceback", "RuntimeError")):
                warmup.append(line)
            else:
                lines.append(line)
        print("SERVER_LOG_FILE", str(path), flush=True)
        if warmup:
            print("WARMUP_PROGRESS", warmup[-1], flush=True)
        if lines:
            print("\n".join(lines)[-35000:], flush=True)
    for pattern in ("config.yaml", "**/readiness.json", "**/server-info.json", "**/summary.json", "**/*vs*.json",
                    "**/*preflight*.json", "**/long-commits.json", "**/cycle-summary.json", "**/nsp/runs/*/run.json",
                    "**/nsp/runs/*/attempts/*/status.json", "logs/runtime-finished-replica-0.json"):
        for path in sorted(run.glob(pattern)):
            raw = path.read_bytes()
            fingerprint = hashlib.sha256(raw).hexdigest()
            if seen.get(str(path)) == fingerprint:
                continue
            seen[str(path)] = fingerprint
            receipt = json.loads(raw)
            if path.name == "server-info.json":
                print("SERVER_READY", str(path), flush=True)
            elif path.name == "status.json":
                print("NSP_STATUS", str(path), json.dumps({k: receipt.get(k) for k in
                    ("state", "started_at", "finished_at", "exit_code", "error")}), flush=True)
            elif path.name == "config.yaml":
                print("CONFIG_VALID", json.dumps(dict(sha256=fingerprint, config=receipt)), flush=True)
            else:
                print("ARTIFACT_STATUS", str(path), raw.decode()[:12000], flush=True)
    if (run / "logs/runtime-finished-replica-0.json").is_file():
        print("OBSERVER_FINISHED", flush=True)
        break
    time.sleep(15)
else:
    raise TimeoutError("bounded 64K observer expired")
