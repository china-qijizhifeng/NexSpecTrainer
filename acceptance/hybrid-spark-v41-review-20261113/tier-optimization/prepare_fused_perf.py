"""Freeze full-model evidence for the separately accepted AV fusion kernels."""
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
GATE = HERE.parent / "tier-fused-gate-r1"
OUT = HERE.parent / "tier-fused-perf-r1"
OUT.mkdir(exist_ok=False)
gate_preparation = json.loads((GATE / "preparation.json").read_text())
prior = json.loads((GATE / "artifacts/run/run.json").read_text())
assert prior["yicloud"]["terminal_phase"] == "Succeeded"
PARENT = gate_preparation["source_commit"]
REF = "refs/codex/hybrid-av-tier-fused-perf-20261114-r1"
ROOT = "/mnt/work/shom/hybrid-spark-native-v41-av-tier-fused-perf-20261114-r1"
inputs = json.loads((HERE / "controller-inputs.json").read_text())


def git(*argv, env=None, input=None):
    return subprocess.check_output(["git", "-C", str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


paths = [str((HERE / name).relative_to(REPO)) for name in ("run_tiers.py", "prepare_fused_perf.py")]
with tempfile.TemporaryDirectory(prefix="hybrid-fused-perf-index-") as temporary:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
    git("read-tree", PARENT, env=env)
    git("add", "--", *paths, env=env)
    tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", PARENT, input=b"Compare fused AV preparation against immutable native AV adapter\n")
git("update-ref", REF, commit)
git("bundle", "create", str(OUT / "source.bundle"), REF, "^" + PARENT)
raw = (OUT / "source.bundle").read_bytes()
source = ROOT + "/source"
run = "/mnt/work/shom/training_runs/hybrid-v41-av-fused-perf-" + commit[:7] + "-r1"
inputs.update(control_root=ROOT, run_dir=run, source_base=gate_preparation["control_root"] + "/source",
    source_ref=REF, source_commit=commit, source_bundle=base64.b64encode(raw).decode(),
    source_bundle_sha256=hashlib.sha256(raw).hexdigest(), prior_run=gate_preparation["run_dir"],
    prior_uuid=prior["uuid"], prior_terminal_phase="Succeeded")
inputs["gpu_payload"]["Name"] = "hybrid-v41-av-fused-perf-r1"
inputs["gpu_payload"]["TaskSpecs"]["t0"]["MaxRunningDuration"] = "1h"
inputs["gpu_payload"]["TaskSpecs"]["t0"]["Env"]["PYTHONPATH"] = inputs["preflight_environment"]["PYTHONPATH"] = ":".join([
    source, "/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages", "/opt/nexspec/overlay", "/opt/nexspec/tile"])
old_command = inputs["gpu_command"][2]
# Reuse the exact approved model/data/cache argv, changing only source/output
# paths and the explicitly recorded two-pass module comparison.
namespace = {}
exec(old_command[:old_command.index("\nimport json,os,runpy,subprocess")], namespace)
old_source = json.loads((HERE / "controller-inputs.json").read_text())["control_root"] + "/source"
old_run = json.loads((HERE / "preparation.json").read_text())["run_dir"]
argv = [value.replace(old_source, source).replace(old_run, run) for value in namespace["parameters"]["argv"]]
argv += ["--runtime-baseline", "9791b7dfbe5944119ba163ff850b23df9b6fc140", "--rightsize-baseline", "--passes", "2"]
body = old_command[old_command.index("\nimport json,os,runpy,subprocess"):].replace("repeats=2", "repeats=1")
inputs["gpu_command"] = ["python3", "-c", "parameters=" + repr(dict(argv=argv, source_commit=commit,
    server_order=["old-1", "new-1"])) + body]
write("controller-inputs.json", inputs)
controller = (HERE / "controller.py").read_text().replace('"hybrid-v41-av-tier"', '"hybrid-v41-av-fused-perf"')
for name in ("controller.py", "monitor.py", "submit.py", "observer.py"):
    (OUT / name).write_text(controller if name == "controller.py" else (HERE / name).read_text())
for kind in ("control", "observer"):
    payload = json.loads((HERE / (kind + "-payload.json")).read_text())
    payload["Name"] = "hybrid-v41-av-fused-perf-r1-" + kind
    task = payload["TaskSpecs"]["t0"]
    task["MaxRunningDuration"] = "2h"
    if kind == "observer":
        task.update(CPU="4", Memory="16Gi")
    task["Command"] = (["python3", "-c", controller,
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()] if kind == "control" else
        ["python3", "-c", (HERE / "observer.py").read_text(), run, ROOT])
    write(kind + "-payload.json", payload)
write("preparation.json", dict(source_commit=commit, parent=PARENT, source_ref=REF, run_dir=run,
    bundle_sha256=hashlib.sha256(raw).hexdigest(), gpu_count=8, measured_requests=242, repeats=1,
    workload_kind="training", control_root=ROOT, comparison="fused versus preceding adapter; both exact cap rightsizing"))
print("FUSED_PERF_PREPARED", commit, run)
