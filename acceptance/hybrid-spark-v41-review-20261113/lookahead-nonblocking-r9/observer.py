"""Read shared DeNovo 8K-bin run progress without changing source or jobs."""
import hashlib
import json
from pathlib import Path
import sys
import time


run = Path(sys.argv[1])
positions, seen, request_positions, request_counts, partial = {}, {}, {}, {}, {}
for tick in range(1960):
    for path in sorted(run.glob("logs/replica-*.log")):
        offset = positions.get(str(path), 0)
        size = path.stat().st_size
        if size <= offset:
            continue
        with path.open("rb") as source:
            source.seek(offset)
            raw = source.read().decode(errors="replace")
        positions[str(path)] = size
        print("RUNTIME_PROGRESS", str(path), raw[-16000:], flush=True)
    for path in sorted(run.glob("**/server.log")):
        offset = positions.get(str(path), 0)
        size = path.stat().st_size
        if size <= offset:
            continue
        with path.open("rb") as source:
            source.seek(offset)
            raw = source.read().decode(errors="replace")
        positions[str(path)] = size
        lines, warmup = [], []
        for line in raw.splitlines():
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
    for pattern in ("**/probe-trace-rank-*.jsonl", "**/decision-trace-rank-*.json", "**/decision-trace-rank-*.json", "**/decision-trace-rank-*.json", "**/decision-trace-rank-*.json", "**/decision-trace-rank-*.json", "**/decision-trace-rank-*.json", "**/attempts/*/worker.log"):
        for path in sorted(run.glob(pattern)):
            offset = positions.get(str(path), 0)
            size = path.stat().st_size
            if size <= offset:
                continue
            with path.open('rb') as source:
                source.seek(offset)
                raw = source.read().decode(errors='replace')
            positions[str(path)] = size
            print('PROBE_TRACE', str(path), raw[-16000:], flush=True)
    for path in sorted(run.glob("**/cells.jsonl")):
        raw = path.read_bytes()
        complete_lines = raw.split(b"\n")[:-1]
        if request_counts.get(str(path), 0) != len(complete_lines):
            rows = [json.loads(line) for line in complete_lines if line.strip()]
            if rows:
                last = rows[-1]
                print("COST_PROGRESS", json.dumps(dict(cells=len(rows), repeat=last["repeat"],
                    requested_m=last["requested_m"], context_bin=last["ctx_bin_lower"],
                    median_step_ms=last["median_step_seconds"]*1000)), flush=True)
            request_counts[str(path)] = len(complete_lines)
    for path in sorted(run.glob("**/nsp/runs/*/attempts/*/requests.jsonl")):
        key = str(path)
        offset = request_positions.get(key, 0)
        size = path.stat().st_size
        if size <= offset:
            continue
        with path.open("rb") as source:
            source.seek(offset)
            data = partial.get(key, b"") + source.read()
        request_positions[key] = size
        rows = data.split(b"\n")
        partial[key] = rows.pop()
        complete = [json.loads(row) for row in rows if row.strip()]
        request_counts[key] = request_counts.get(key, 0) + len(complete)
        if complete:
            print("REQUEST_PROGRESS", key, json.dumps(dict(measured_receipts=request_counts[key],
                last_sample_id=complete[-1].get("sample_id"))), flush=True)
    for pattern in ("config.yaml", "**/readiness.json", "**/server-info.json", "**/summary.json", "**/*vs*.json",
                    "**/*preflight*.json", "**/long-commits.json", "**/cycle-summary.json", "**/fit.json", "**/actual-av-validation.json", "**/native-load-check.json", "**/nsp/runs/*/run.json",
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
    if Path(sys.argv[2], "control/controller-finished.json").is_file():
        print("OBSERVER_FINISHED", flush=True)
        break
    manifest = json.loads((run / "run.json").read_text()) if (run / "run.json").is_file() else {}
    if manifest.get("yicloud", {}).get("terminal_reconciled_at") or (run / "logs/runtime-finished-replica-0.json").is_file():
        print("OBSERVER_FINISHED", flush=True)
        break
    time.sleep(15)
else:
    raise TimeoutError("bounded 8K-bin observer expired")
