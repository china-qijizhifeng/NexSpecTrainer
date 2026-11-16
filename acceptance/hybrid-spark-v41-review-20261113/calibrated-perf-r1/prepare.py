"""Freeze only the throughput experiment without changing the user's index."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PRIOR = HERE.parent / "av-r5"
PARENT = "2b67c2eb80802c12e07e9b6236b39f59aae45faf"
REF = "refs/codex/hybrid-calibrated-throughput-20261114-r1"
ROOT = "/mnt/work/shom/hybrid-spark-native-v41-calibrated-throughput-20261114-r1"
assert not (HERE / "preparation.json").exists()
released = json.loads((PRIOR / "resource-receipts.json").read_text())
assert released["all_terminal"] and released["actual_av_completed"]
assert released["source_commit"] == PARENT
inputs = json.loads((PRIOR / "controller-inputs.json").read_text())
code = HERE.parent / "calibrated-throughput"
for original, name in ((HERE.parent / "acceptance-r1/artifacts/run/full-model/reused-ngram-calibrator.json", "old-ngram-calibrator.json"),
        (HERE.parent / "calibration/source-dedup/ngram-calibrator.json", "new-ngram-calibrator.json"),
        (PRIOR / "artifacts/run/full-model/tables/equal-bin-bs1.json", "measured-sps-bs1.json")):
    shutil.copy2(original, code / name)


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n")


def git(*args, env=None, input=None):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=env, input=input).decode().strip()


paths = [str(path.relative_to(REPO)) for path in sorted(code.iterdir()) if path.is_file()]
runtime = sorted((REPO / "specforge/hybrid").glob("*.py")) + [
    REPO / "patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch",
    REPO / "patches/sglang/v41-hybrid-spark-38d9e4a3fe/manifest.json",
    REPO / "specforge/nsp/eval_config.py", REPO / "specforge/nsp/serving_eval.py"]
for path in runtime:
    assert subprocess.check_output(["git", "-C", str(REPO), "show", PARENT + ":" + str(path.relative_to(REPO))]) == path.read_bytes(), path
with tempfile.TemporaryDirectory(prefix="hybrid-throughput-index-") as directory:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / "index"))
    git("read-tree", PARENT, env=env)
    git("add", "--", *paths, env=env)
    tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", PARENT,
                 input=b"Measure calibrated Hybrid AV against old calibration and DSPARK\n")
git("update-ref", REF, commit)
git("bundle", "create", str(HERE / "source.bundle"), REF, "^" + PARENT)
raw = (HERE / "source.bundle").read_bytes()
run = "/mnt/work/shom/training_runs/hybrid-v41-calibrated-perf-" + commit[:7] + "-r1"
source = ROOT + "/source"
inputs.update(control_root=ROOT, run_dir=run, prior_run=released["run_dir"],
    prior_uuid=released["managed_uuid"], prior_terminal_phase="Succeeded",
    source_base=inputs["control_root"] + "/source", source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(raw).decode(), source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs["gpu_payload"]["Name"] = "hybrid-v41-calibrated-throughput-r1"
spec = inputs["gpu_payload"]["TaskSpecs"]["t0"]
spec["Env"]["PYTHONPATH"] = inputs["preflight_environment"]["PYTHONPATH"] = ":".join([
    source, "/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages", "/opt/nexspec/overlay", "/opt/nexspec/tile"])
spec["MaxRunningDuration"] = "3h"
argv = ["python3", source + "/acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/run_benchmark.py",
    "--prompts", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/measured-prompts.jsonl",
    "--prompt-manifest", "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/inputs.json",
    "--old-calibrator", source + "/acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/old-ngram-calibrator.json",
    "--new-calibrator", source + "/acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/new-ngram-calibrator.json",
    "--sps-table", source + "/acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/measured-sps-bs1.json",
    "--model", "/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "--output-dir", run + "/full-model"]
wrapper = inputs["gpu_command"][2]
body = wrapper[wrapper.index("\nimport json,os,runpy,subprocess"):]
start = body.index("Path(os.environ['RUN_DIR'],'config.yaml').write_text(")
end = body.index("\nos.execvp", start)
body = body[:start] + "Path(os.environ['RUN_DIR'],'config.yaml').write_text(json.dumps(dict(kind='native-calibrated-denovo-throughput',source_commit=parameters['source_commit'],argv=parameters['argv'],tensor_parallel=8,expert_parallel=8,concurrency=1,simulation=False,max_new_tokens=512,repeats=3,server_order=parameters['server_order'],numerical_equivalence_tested=False,kernel_cache=settings),indent=2))" + body[end:]
wrapper = "parameters=" + repr(dict(argv=argv, source_commit=commit,
    server_order=["dspark-1", "old-1", "new-1", "new-2", "dspark-2", "old-2", "old-3", "new-3", "dspark-3"])) + body
compile(wrapper, "<calibrated-perf-wrapper>", "exec")
inputs["gpu_command"] = ["python3", "-c", wrapper]
write("controller-inputs.json", inputs)
controller = (PRIOR / "controller.py").read_text()
controller = controller.replace('"hybrid-v41-review-av-cost", "--retry-of", "f64f4b60-e1a4-47af-9c6e-5f13064b9c29"',
                                '"hybrid-v41-calibrated-throughput"')
controller = controller.replace("12000", "3000")
anchor = '            files[prefix + "/" + str(path.relative_to(directory))] = path'
controller = controller.replace(anchor,
    '            if path.name == "prompts.jsonl":\n'
    '                continue  # Duplicate frozen prompt copies remain on GPFS.\n' + anchor)
controller = controller.replace('    raw = archive.getvalue()',
    '    raw = archive.getvalue()\n    (root / "receipt-transport.tar.gz").write_bytes(raw)')
for name in ("observer.py", "monitor.py", "submit.py"):
    (HERE / name).write_text((PRIOR / name).read_text())
(HERE / "controller.py").write_text(controller)
for name in ("controller.py", "observer.py", "monitor.py", "submit.py"):
    compile((HERE / name).read_text(), str(HERE / name), "exec")
for kind in ("control", "observer"):
    payload = json.loads((PRIOR / (kind + "-payload.json")).read_text())
    payload["Name"] = "hybrid-v41-calibrated-perf-r1-" + kind
    payload["TaskSpecs"]["t0"]["MaxRunningDuration"] = "4h"
    payload["TaskSpecs"]["t0"]["Command"] = (["python3", "-c", controller,
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()] if kind == "control"
        else ["python3", "-c", (HERE / "observer.py").read_text(), run, ROOT])
    write(kind + "-payload.json", payload)
write("preparation.json", dict(source_commit=commit, parent=PARENT, tree=tree, source_ref=REF,
    bundle_bytes=len(raw), bundle_sha256=hashlib.sha256(raw).hexdigest(), control_root=ROOT, run_dir=run,
    runtime_identical_to_av_r5=True, skill_commit=inputs["skill_commit"], gpu_count=8,
    measured_requests=1089, heldout_prefixes=29, repeats=3, numerical_equivalence_tested=False,
    frozen_files={path:hashlib.sha256((REPO / path).read_bytes()).hexdigest() for path in paths}))
print("CALIBRATED_PERF_PREPARED", commit, run, "bundle_bytes=" + str(len(raw)))
