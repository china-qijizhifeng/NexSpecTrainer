"""Prepare a single-H200 managed module gate without changing the live run."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE.parent / "tier-fused-gate-r1"
OUT.mkdir(exist_ok=False)
OLD = HERE.parent / "calibrated-perf-r1"
PARENT = json.loads((HERE / "preparation.json").read_text())["source_commit"]
REF = "refs/codex/hybrid-av-tier-fused-20261114-r1"
ROOT = "/mnt/work/shom/hybrid-spark-native-v41-av-tier-fused-20261114-r1"
inputs = json.loads((HERE / "controller-inputs.json").read_text())
paths = ["specforge/hybrid/kernels.py", "specforge/hybrid/selection.py", "specforge/hybrid/sglang_runtime.py",
         "tests/test_runtime/test_hybrid_runtime.py",
         str((HERE / "fused_planning_gate.py").relative_to(REPO))]


def git(*argv, env=None, input=None):
    return subprocess.check_output(["git", "-C", str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


with tempfile.TemporaryDirectory(prefix="hybrid-fused-index-") as temporary:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
    git("read-tree", PARENT, env=env)
    git("add", "--", *paths, env=env)
    tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", PARENT, input=b"Fuse single-chain AV counting and Hybrid CSR preparation\n")
git("update-ref", REF, commit)
git("bundle", "create", str(OUT / "source.bundle"), REF, "^" + PARENT)
raw = (OUT / "source.bundle").read_bytes()
source = ROOT + "/source"
run = "/mnt/work/shom/training_runs/hybrid-v41-av-fused-gate-" + commit[:7] + "-r1"
released = json.loads((OLD / "resource-receipts.json").read_text())
inputs.update(control_root=ROOT, run_dir=run, source_base=inputs["control_root"] + "/source",
    source_ref=REF, source_commit=commit, source_bundle=base64.b64encode(raw).decode(),
    source_bundle_sha256=hashlib.sha256(raw).hexdigest(), prior_run=released["run_dir"],
    prior_uuid=released["managed_uuid"], prior_terminal_phase="Failed")
inputs["gpu_payload"]["Name"] = "hybrid-v41-av-fused-gate-r1"
spec = inputs["gpu_payload"]["TaskSpecs"]["t0"]
spec.update(GPU="1", CPU="8", Memory="80Gi", MaxRunningDuration="20m")
spec["Env"]["PYTHONPATH"] = inputs["preflight_environment"]["PYTHONPATH"] = ":".join([
    source, "/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages", "/opt/nexspec/overlay", "/opt/nexspec/tile"])
argv = ["python3", source + "/acceptance/hybrid-spark-v41-review-20261113/tier-optimization/fused_planning_gate.py",
        "--output", run + "/fused-planning-gate.json"]
wrapper = inputs["gpu_command"][2]
start = wrapper.index("\nimport json,os,runpy,subprocess")
body = wrapper[start:]
body = body.replace("assert len(rows)==8", "assert len(rows)==1")
end_start = body.index("Path(os.environ['RUN_DIR'],'config.yaml').write_text(")
end = body.index("\nos.execvp", end_start)
body = body[:end_start] + body[end:]
inputs["gpu_command"] = ["python3", "-c", "parameters=" + repr(dict(argv=argv)) + body]
write("controller-inputs.json", inputs)
controller = (HERE / "controller.py").read_text().replace('"--workload-kind", "training"', '"--workload-kind", "module"')
controller = controller.replace('("GPU", "8"), ("CPU", "64"), ("Memory", "640Gi")',
                                '("GPU", "1"), ("CPU", "8"), ("Memory", "80Gi")')
controller = controller.replace('"hybrid-v41-av-tier"', '"hybrid-v41-av-fused-gate"')
for name in ("controller.py", "monitor.py", "submit.py"):
    (OUT / name).write_text(controller if name == "controller.py" else (HERE / name).read_text())
payload = json.loads((HERE / "control-payload.json").read_text())
payload["Name"] = "hybrid-v41-av-fused-gate-r1-control"
payload["TaskSpecs"]["t0"]["MaxRunningDuration"] = "1h"
payload["TaskSpecs"]["t0"]["Command"] = ["python3", "-c", controller,
    base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()]
write("control-payload.json", payload)
# The same immutable-ID observer works with one transport job.
submit = (OUT / "submit.py").read_text().replace("for kind in ('observer', 'control'):", "for kind in ('control',):")
(OUT / "submit.py").write_text(submit)
write("preparation.json", dict(source_commit=commit, parent=PARENT, source_ref=REF, run_dir=run,
    bundle_sha256=hashlib.sha256(raw).hexdigest(), gpu_count=1, workload_kind="module", control_root=ROOT))
print("FUSED_GATE_PREPARED", commit, run)
