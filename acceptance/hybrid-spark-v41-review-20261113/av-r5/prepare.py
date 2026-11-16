"""Freeze an actual-AV-only retry and reuse the complete measured r3 costs."""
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
PRIOR = HERE.parent / "av-r4"
PARENT = "dfd548e2ee37e528e52634cf9bf2454f889cdd43"
REF = "refs/codex/hybrid-review-av-actual-20261113-r5"
ROOT = "/mnt/work/shom/hybrid-spark-native-v41-review-av-cost-20261113-r5"
CALIBRATOR = "acceptance/hybrid-spark-v41-review-20261113/calibration/source-dedup/ngram-calibrator.json"
assert not (HERE / "preparation.json").exists()
released = json.loads((PRIOR / "resource-state.json").read_text())
assert released["all_terminal"]
assert not released["actual_av_completed"]
assert released["source_commit"] == PARENT
prior_inputs = json.loads((PRIOR / "controller-inputs.json").read_text())
reuse = "/mnt/work/shom/training_runs/hybrid-v41-review-av-3d5df4a-r3/full-model"
expected_table = "1d31c2432200e3d256f481333d6922ab92eb279fd332e591d3323dd0fb06c88c"
assert json.loads((HERE.parent / "av-r3/resource-receipts.json").read_text())["measured_table_sha256"]["equal-bin-bs1.json"] == expected_table


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n")


def git(*args, env=None, input=None):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=env, input=input).decode().strip()


paths = [CALIBRATOR, *[str(path.relative_to(REPO)) for path in
    sorted((HERE.parent / "av-cost").glob("*.py"))],
    "acceptance/hybrid-spark-v41-review-20261113/av-cost/resume-cost-origin.json",
    "acceptance/hybrid-spark-v41-review-20261113/av-cost/README.md"]
assert "--actual-only" in (HERE.parent / "av-cost/run_cost.py").read_text()
assert "--resume-cost-dir" in (HERE.parent / "av-cost/run_cost.py").read_text()
runtime = sorted((REPO / "specforge/hybrid").glob("*.py")) + [
    REPO / "patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch",
    REPO / "patches/sglang/v41-hybrid-spark-38d9e4a3fe/manifest.json",
    REPO / "specforge/nsp/eval_config.py", REPO / "specforge/nsp/serving_eval.py"]
for path in runtime:
    assert subprocess.check_output(["git", "-C", str(REPO), "show", PARENT + ":" + str(path.relative_to(REPO))]) == path.read_bytes(), path
with tempfile.TemporaryDirectory(prefix="hybrid-av-actual-index-") as directory:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / "index"))
    git("read-tree", PARENT, env=env)
    git("add", "--", *paths, env=env)
    tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", PARENT,
                 input=b"Validate native Hybrid AV with frozen measured costs\n")
git("update-ref", REF, commit)
git("bundle", "create", str(HERE / "source.bundle"), REF, "^" + PARENT)
raw = (HERE / "source.bundle").read_bytes()
run = "/mnt/work/shom/training_runs/hybrid-v41-review-av-" + commit[:7] + "-r5"
source = ROOT + "/source"
inputs = prior_inputs
inputs.update(control_root=ROOT, run_dir=run,
    prior_run=released["run_dir"], prior_uuid=released["managed_uuid"],
    prior_terminal_phase="Failed", source_base=prior_inputs["control_root"] + "/source",
    source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(raw).decode(),
    source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs["gpu_payload"]["Name"] = "hybrid-v41-review-av-actual-r5"
inputs["gpu_payload"]["TaskSpecs"]["t0"]["Env"]["PYTHONPATH"] = inputs["preflight_environment"]["PYTHONPATH"] = ":".join([
    source, "/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages",
    "/opt/nexspec/overlay", "/opt/nexspec/tile"])
inputs["gpu_payload"]["TaskSpecs"]["t0"]["MaxRunningDuration"] = "30m"
wrapper = prior_inputs["gpu_command"][2]
wrapper_body = wrapper[wrapper.index("\nimport json,os,runpy,subprocess"):]
config_start = wrapper_body.index("Path(os.environ['RUN_DIR'],'config.yaml').write_text(")
config_end = wrapper_body.index("\nos.execvp", config_start)
wrapper_body = wrapper_body[:config_start] + "Path(os.environ['RUN_DIR'],'config.yaml').write_text(json.dumps(dict(kind='native-hybrid-bs1-actual-av-revalidation',source_commit=parameters['source_commit'],argv=parameters['argv'],reused_cost_dir=parameters['reused_cost_dir'],table_sha256=parameters['table_sha256'],tensor_parallel=8,expert_parallel=8,concurrency=1,simulation=False,actual_av_max_output_tokens=512,numerical_equivalence_tested=False,kernel_cache=settings),indent=2))" + wrapper_body[config_end:]
argv = ["python3", source + "/acceptance/hybrid-spark-v41-review-20261113/av-cost/run_cost.py",
    "--prompts", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/measured-prompts.jsonl",
    "--prompt-manifest", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/inputs.json",
    "--calibrator", source + "/" + CALIBRATOR,
    "--model", "/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "--output-dir", run + "/full-model", "--actual-only", "--resume-cost-dir", reuse]
wrapper = "parameters=" + repr(dict(argv=argv, source_commit=commit,
    reused_cost_dir=reuse, table_sha256=expected_table)) + wrapper_body
compile(wrapper, "<actual-av-wrapper>", "exec")
inputs["gpu_command"] = ["python3", "-c", wrapper]
write("controller-inputs.json", inputs)
controller = (PRIOR / "controller.py").read_text().replace(
    "2792f1c1-47ae-486f-a85f-dfb1616874c9", released["managed_uuid"])
controller = controller.replace("6000", "12000")
for name in ("observer.py", "monitor.py", "submit.py"):
    (HERE / name).write_text((PRIOR / name).read_text())
(HERE / "controller.py").write_text(controller)
for name in ("controller.py", "observer.py", "monitor.py", "submit.py"):
    compile((HERE / name).read_text(), str(HERE / name), "exec")
for kind in ("control", "observer"):
    payload = json.loads((PRIOR / f"{kind}-payload.json").read_text())
    payload["Name"] = "hybrid-v41-review-av-actual-r5-" + kind
    payload["TaskSpecs"]["t0"]["MaxRunningDuration"] = "45m"
    if kind == "control":
        command = ["python3", "-c", controller,
            base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()]
    else:
        command = ["python3", "-c", (HERE / "observer.py").read_text(), run, ROOT]
    payload["TaskSpecs"]["t0"]["Command"] = command
    write(kind + "-payload.json", payload)
write("preparation.json", dict(source_commit=commit, parent=PARENT, tree=tree,
    source_ref=REF, bundle_bytes=len(raw), bundle_sha256=hashlib.sha256(raw).hexdigest(),
    control_root=ROOT, run_dir=run, runtime_identical_to_cost_r3=True,
    calibrator_sha256=hashlib.sha256((REPO / CALIBRATOR).read_bytes()).hexdigest(),
    skill_commit=inputs["skill_commit"], actual_av_requests=9, cost_requests=0,
    reused_cost_dir=reuse, measured_table_sha256=expected_table, gpu_count=8,
    retry_of=released["managed_uuid"], numerical_equivalence_tested=False,
    frozen_files={path:hashlib.sha256((REPO / path).read_bytes()).hexdigest() for path in paths}))
print("AV_ACTUAL_PREPARED", commit, run, "bundle_bytes=" + str(len(raw)))
