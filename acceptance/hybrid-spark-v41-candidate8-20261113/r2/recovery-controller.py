"""Transport frozen DeNovo prefixes and pinned source, then manage one GPU run."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


inputs = json.loads(base64.b64decode(sys.argv[1]))
root = Path(inputs["control_root"])
root.mkdir(exist_ok=True)
control = root / "control"
control.mkdir(exist_ok=True)
source = root / "source"
skill = root / "yicloud-skill"
run = Path(inputs["run_dir"])
env = {key: value for key, value in os.environ.items()
       if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
for name, path in (("YICLOUD_PUBLIC_KEY", "/.auth/accesskey_id"),
                   ("YICLOUD_SECRET_KEY", "/.auth/accesskey_secret")):
    if not env.get(name):
        env[name] = Path(path).read_text().strip()


def call(argv, label, call_env=None):
    print("CONTROL_COMMAND", json.dumps(argv), flush=True)
    result = subprocess.run(argv, env=call_env or env, capture_output=True, text=True)
    (control / (label + ".stdout")).write_text(result.stdout)
    (control / (label + ".stderr")).write_text(result.stderr)
    print(result.stdout, flush=True)
    print(result.stderr, file=sys.stderr, flush=True)
    if result.returncode:
        raise RuntimeError(label + " exited " + str(result.returncode))
    return result.stdout


def unpack_bundle(label):
    if label + "_bundle_parts" in inputs:
        fragments = []
        for part in inputs[label + "_bundle_parts"]:
            content = Path(part["path"]).read_bytes()
            if len(content) != part["bytes"] or hashlib.sha256(content).hexdigest() != part["sha256"]:
                raise RuntimeError(label + " source transport part differs")
            fragments.append(content)
        raw = b"".join(fragments)
    else:
        raw = base64.b64decode(inputs[label + "_bundle"])
    expected = inputs[label + "_bundle_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(label + " bundle hash differs")
    path = control / (label + ".bundle")
    path.write_bytes(raw)
    return path


def collect():
    files = {}
    for directory, prefix in ((control, "control"), (run, "run")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix not in {".json", ".jsonl", ".yaml", ".log", ".stdout", ".stderr", ".txt", ".gz"}:
                continue
            if any(part in {"source", ".git", "__pycache__", "cache"} or part.startswith("runtime-") for part in path.relative_to(directory).parts[:-1]):
                continue
            if path.stat().st_size > 128 * 1024 * 1024:
                raise RuntimeError("receipt exceeds transfer bound: " + str(path))
            files[prefix + "/" + str(path.relative_to(directory))] = path
    receipt_bytes = sum(path.stat().st_size for path in files.values())
    if receipt_bytes > 2 * 1024 ** 3:
        raise RuntimeError("receipt total exceeds 2 GiB transfer bound")
    index = control / "artifact-index.json"
    index.write_text(json.dumps(dict(files={name: dict(bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for name, path in files.items()}), indent=2) + "\n")
    files["control/artifact-index.json"] = index
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz", compresslevel=6) as bundle:
        for name, path in files.items():
            bundle.add(path, arcname=name, recursive=False)
    raw = archive.getvalue()
    print("DENOVO_CTX8K_RECEIPTS_METADATA", json.dumps(dict(files=len(files), bytes=sum(p.stat().st_size for p in files.values()),
        archive_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())), flush=True)
    encoded = base64.b64encode(raw).decode()
    print("DENOVO_CTX8K_RECEIPTS_BEGIN", flush=True)
    chunks = [encoded[offset:offset + 6000] for offset in range(0, len(encoded), 6000)]
    for index, chunk in enumerate(chunks):
        print("DENOVO_CTX8K_RECEIPT_CHUNK", index, len(chunks), chunk, flush=True)
    print("DENOVO_CTX8K_RECEIPTS_END", flush=True)


def reconcile_managed(cli):
    # Only API observations and the same manifest are retried; never submit again.
    transient = ("timed out", "TimeoutError", "urlopen error", "Connection reset", "Temporary failure")
    for attempt in range(1, 7):
        try:
            call(["python3", cli, "reconcile", str(run), "--direct", "--watch", "--poll-interval", "20", "--execute"],
                 "reconciliation" if attempt == 1 else "reconciliation-resumed-" + str(attempt))
            return
        except RuntimeError:
            label = "reconciliation" if attempt == 1 else "reconciliation-resumed-" + str(attempt)
            stderr = (control / (label + ".stderr")).read_text()
            if not any(marker in stderr for marker in transient) or attempt == 6:
                raise
            manifest = json.loads((run / "run.json").read_text())
            print("RECONCILIATION_TRANSPORT_RETRY", json.dumps(dict(attempt=attempt,
                uuid=manifest["uuid"], job_id=manifest["yicloud"].get("job_id"))), flush=True)
            time.sleep(20)


try:
    control.mkdir(exist_ok=True)
    skill = Path(inputs['skill_base'])
    cli = str(skill / 'scripts/training_run.py')
    reconcile_managed(cli)
finally:
    (control / "controller-finished.json").write_text(json.dumps({"finished": True}))
    collect()
