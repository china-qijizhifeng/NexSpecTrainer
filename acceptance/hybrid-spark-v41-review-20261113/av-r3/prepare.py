"""Retry CPU transport with new identities and the unchanged AV source bundle."""
import base64
import hashlib
import json
from pathlib import Path
import zlib


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "av-r2"
assert not (HERE / "preparation.json").exists()
released = json.loads((PRIOR / "resource-receipts.json").read_text())
assert released["all_terminal"] and not released["gpu_created"]
before = json.loads((PRIOR / "preparation.json").read_text())
old_root = before["control_root"]
new_root = old_root.removesuffix("-r2") + "-r3"
old_run = before["run_dir"]
new_run = old_run.removesuffix("-r2") + "-r3"


def replace(value):
    if isinstance(value, str):
        return value.replace(old_root, new_root).replace(old_run, new_run)
    if isinstance(value, list):
        return [replace(item) for item in value]
    if isinstance(value, dict):
        return {key: replace(item) for key, item in value.items()}
    return value


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n")


inputs = replace(json.loads((PRIOR / "controller-inputs.json").read_text()))
inputs["gpu_payload"]["Name"] = "hybrid-v41-review-av-cost-r3"
assert inputs["source_base"].endswith("av-cost-20261113-r1/source")
assert inputs["prior_run"].endswith("hybrid-v41-review-av-6e222c2-r1")
assert inputs["source_commit"] == before["source_commit"] == "3d5df4a47b2fc9dbc3eb62602301faea5fa9a0cb"
raw = (PRIOR / "source.bundle").read_bytes()
assert hashlib.sha256(raw).hexdigest() == before["bundle_sha256"]
assert base64.b64decode(inputs["source_bundle"]) == raw
assert inputs["source_ref"] == before["source_ref"]
(HERE / "source.bundle").write_bytes(raw)
write("controller-inputs.json", inputs)

for name in ("controller.py", "observer.py", "monitor.py", "submit.py"):
    source = (PRIOR / name).read_text()
    assert old_root not in source and old_run not in source
    compile(source, str(HERE / name), "exec")
    (HERE / name).write_text(source)

for kind in ("observer", "control"):
    payload = replace(json.loads((PRIOR / f"{kind}-payload.json").read_text()))
    payload["Name"] = "hybrid-v41-review-av-cost-r3-" + kind
    assert all(int(task["GPU"]) == 0 for task in payload["TaskSpecs"].values())
    if kind == "control":
        payload["TaskSpecs"]["t0"]["Command"] = [
            "python3", "-c", (HERE / "controller.py").read_text(),
            base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode(),
        ]
    else:
        payload["TaskSpecs"]["t0"]["Command"] = [
            "python3", "-c", (HERE / "observer.py").read_text(), new_run, new_root,
        ]
    write(kind + "-payload.json", payload)

after = dict(before, control_root=new_root, run_dir=new_run,
             transport_retry_of="av-r2", source_reused=True,
             prior_transport_resources=released["jobs"])
write("preparation.json", after)
print("AV_TRANSPORT_PREPARED", inputs["source_commit"], new_root, new_run)
