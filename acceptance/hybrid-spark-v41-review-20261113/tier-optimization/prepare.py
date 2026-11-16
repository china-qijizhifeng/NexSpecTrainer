"""Freeze the AV tier experiment using a private index and immutable source."""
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
PRIOR = HERE.parent / "calibrated-perf-r1"
PARENT = "cd49c80802b855720b774a6b4ba384ded47dbb69"
REF = "refs/codex/hybrid-av-tier-20261114-r1"
ROOT = "/mnt/work/shom/hybrid-spark-native-v41-av-tier-20261114-r1"
assert not (HERE / "preparation.json").exists()
released = json.loads((PRIOR / "resource-receipts.json").read_text())
assert released["all_terminal"] and released["measurement_state"] == "completed"
inputs = json.loads((PRIOR / "controller-inputs.json").read_text())


def git(*argv, env=None, input=None):
    return subprocess.check_output(["git", "-C", str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n")


paths = [str(path.relative_to(REPO)) for path in sorted(HERE.glob("*.py"))]
paths += ["specforge/hybrid/config.py", "specforge/hybrid/sglang_runtime.py",
          "tests/test_runtime/test_hybrid_runtime.py",
          "acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/run_benchmark.py",
          "acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/analyze_benchmark.py"]
with tempfile.TemporaryDirectory(prefix="hybrid-tier-index-") as temporary:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
    git("read-tree", PARENT, env=env)
    git("add", "--", *paths, env=env)
    tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", PARENT,
                 input=b"Measure selective AV graph rightsizing on DeNovo validation\n")
git("update-ref", REF, commit)
git("bundle", "create", str(HERE / "source.bundle"), REF, "^" + PARENT)
raw = (HERE / "source.bundle").read_bytes()
run = "/mnt/work/shom/training_runs/hybrid-v41-av-tier-" + commit[:7] + "-r1"
source = ROOT + "/source"
old_root = inputs["control_root"]
inputs.update(control_root=ROOT, run_dir=run, prior_run=released["run_dir"], prior_uuid=released["managed_uuid"],
    prior_terminal_phase=released["jobs"]["gpu"]["phase"], source_base=old_root + "/source",
    source_commit=commit, source_ref=REF, source_bundle=base64.b64encode(raw).decode(),
    source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs["gpu_payload"]["Name"] = "hybrid-v41-av-tier-r1"
spec = inputs["gpu_payload"]["TaskSpecs"]["t0"]
spec["MaxRunningDuration"] = "2h"
spec["Env"]["PYTHONPATH"] = inputs["preflight_environment"]["PYTHONPATH"] = ":".join([
    source, "/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages", "/opt/nexspec/overlay", "/opt/nexspec/tile"])
bench = source + "/acceptance/hybrid-spark-v41-review-20261113/"
argv = ["python3", bench + "tier-optimization/run_tiers.py",
    "--prompts", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/measured-prompts.jsonl",
    "--prompt-manifest", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/inputs.json",
    "--new-calibrator", bench + "calibrated-throughput/new-ngram-calibrator.json",
    "--sps-table", bench + "calibrated-throughput/measured-sps-bs1.json",
    "--model", "/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017", "--output-dir", run + "/full-model"]
wrapper = inputs["gpu_command"][2]
body = wrapper[wrapper.index("\nimport json,os,runpy,subprocess"):]
body = body.replace("native-calibrated-denovo-throughput", "native-av-tier-throughput").replace("repeats=3", "repeats=2")
wrapper = "parameters=" + repr(dict(argv=argv, source_commit=commit,
    server_order=["old-1", "new-1", "new-2", "old-2"])) + body
compile(wrapper, "<tier-wrapper>", "exec")
inputs["gpu_command"] = ["python3", "-c", wrapper]
write("controller-inputs.json", inputs)
controller = (PRIOR / "controller.py").read_text().replace("hybrid-v41-calibrated-throughput", "hybrid-v41-av-tier")
controller = controller.replace("3000", "1000")
anchor = '    cli = str(skill / "scripts/training_run.py")'
assert controller.count(anchor) == 1
controller = controller.replace(anchor,
    '    call(["python3", str(source / "tests/test_runtime/test_hybrid_runtime.py")], '
    '"cpu-contract-tests", call_env=work_env)\n' + anchor)
(HERE / "controller.py").write_text(controller)
for name in ("observer.py", "monitor.py", "submit.py"):
    (HERE / name).write_text((PRIOR / name).read_text())
for kind in ("control", "observer"):
    payload = json.loads((PRIOR / (kind + "-payload.json")).read_text())
    payload["Name"] = "hybrid-v41-av-tier-r1-" + kind
    payload["TaskSpecs"]["t0"]["MaxRunningDuration"] = "3h"
    payload["TaskSpecs"]["t0"]["Command"] = (["python3", "-c", controller,
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()] if kind == "control"
        else ["python3", "-c", (HERE / "observer.py").read_text(), run, ROOT])
    write(kind + "-payload.json", payload)
write("preparation.json", dict(source_commit=commit, parent=PARENT, tree=tree, source_ref=REF,
    bundle_sha256=hashlib.sha256(raw).hexdigest(), run_dir=run, control_root=ROOT,
    skill_commit=inputs["skill_commit"], gpu_count=8, measured_requests=484, repeats=2,
    numerical_equivalence_tested=False, frozen_files={
        name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in paths}))
print("TIER_PREPARED", commit, run, "bundle_bytes=" + str(len(raw)))
