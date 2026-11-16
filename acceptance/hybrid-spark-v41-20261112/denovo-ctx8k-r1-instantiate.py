"""Freeze DeNovo platform payloads from a committed source; no API mutations."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess


parser = argparse.ArgumentParser()
parser.add_argument("--source-commit", required=True)
args = parser.parse_args()
base = Path(__file__).resolve().parent
commit = args.source_commit
source_base_commit = "f338f2107391f52393474c4605bc009a2ae12d02"
skill_commit = "1ba7959d6a2b839205781ef9c99255df220e2cf2"
root = "/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1"
source = root + "/source"
run = "/mnt/work/shom/training_runs/hybrid-v41-denovo-ctx8k-" + commit[:7] + "-r1"
model = "/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
calibrator = "/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model/nsp/runs/ca_d62dff735e3b41e6b3e1b08a/attempts/0001/ngram-calibrator.json"
calibrator_sha256 = "0f481ca190c4312613fc191ffc94af292407b2f6c3e69f0a4a09bc8b2b8a7d09"
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == commit
subprocess.run(["git", "merge-base", "--is-ancestor", source_base_commit, commit], check=True)
transfer = json.loads((base / "denovo-ctx8k-r1-input-transfer-plan.json").read_text())
for name, expected in transfer["frozen_files"].items():
    raw = (base / "denovo8k-inputs-r2" / name).read_bytes()
    assert len(raw) == expected["bytes"] and hashlib.sha256(raw).hexdigest() == expected["sha256"]
rows = [json.loads(line) for line in (base / "denovo8k-inputs-r2/measured-prompts.jsonl").read_text().splitlines()]
manifest = json.loads((base / "denovo8k-inputs-r2/inputs.json").read_text())
assert len(rows) == manifest["count"] == 121 and manifest["instances"] == 16
assert manifest["selection"]["ctx_bin_width"] == 8192
lengths = [len(row["input_ids"]) for row in rows]
assert max(lengths) + 512 <= 69632
bin_counts = {str(row["lower"]): sum(item["provenance"]["ctx_bin"]["lower"] == row["lower"] for item in rows)
              for row in manifest["selection"]["ctx_bins"]}
assert list(bin_counts.values()) == [2, 9, 15, 16, 16, 16, 16, 16, 15]
frozen = root + "/control/frozen-inputs"
gpu = json.loads((base / "full-r5-payload.json").read_text())
gpu["Name"] = "hybrid-v41-denovo-ctx8k-r1"
spec = gpu["TaskSpecs"]["t0"]
spec["Env"]["PYTHONPATH"] = source + ":/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile"
spec["Command"] = ["true"]
assert [spec[key] for key in ("GPU", "CPU", "Memory", "Replicas")] == ["8", "64", "640Gi", 1]
parameters = dict(source_commit=commit, model=model, calibrator=calibrator, calibrator_sha256=calibrator_sha256,
    prompts=frozen + "/measured-prompts.jsonl", dataset_manifest=frozen + "/inputs.json",
    input_files=transfer["frozen_files"], input_lengths=lengths, count=len(rows), ctx_bin_width=8192,
    bin_counts=bin_counts, exclusions=len(manifest["exclusions"]))
wrapper = "parameters=" + repr(parameters) + "\n" + r'''import hashlib,json,os,runpy,subprocess,sys
from pathlib import Path
workspace=Path(os.environ['WORKSPACE'])
script=workspace/'acceptance/hybrid-spark-v41-20261112/long_context_acceptance.py'
model=Path(parameters['model'])
bundle=workspace/'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
for name,path in [('measured-prompts.jsonl',parameters['prompts']),('inputs.json',parameters['dataset_manifest'])]:
 raw=Path(path).read_bytes()
 expected=parameters['input_files'][name]
 assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],name+' frozen input differs'
assert hashlib.sha256(Path(parameters['calibrator']).read_bytes()).hexdigest()==parameters['calibrator_sha256'],'r4 calibrator differs'
cache=runpy.run_path(str(workspace/'scripts/with_kernel_cache.py'))
settings,directories=cache['cache_environment'](Path('/mnt/work/shom/training_runs/hybrid-v41-full-0fdd86e-r2/cache'),'sglang-03a08910-sm90',dict(os.environ))
for path in set(directories.values()):
 if path:Path(path).mkdir(parents=True,exist_ok=True)
os.environ.update(settings)
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,driver_version','--format=csv,noheader'],text=True)
gpu_rows=[line.strip() for line in inventory.splitlines() if line.strip()]
Path(os.environ['RUN_DIR'],'gpu-inventory.json').write_text(json.dumps(dict(rows=gpu_rows),indent=2)+'\n')
assert len(gpu_rows)==8 and all('H200' in row for row in gpu_rows),'expected eight actual H200 GPUs'
argv=[sys.executable,str(script),'--runtime-bundle',str(bundle),'--model',str(model),'--calibrator',parameters['calibrator'],'--prompts',parameters['prompts'],'--dataset-manifest',parameters['dataset_manifest'],'--launch-timeout-seconds','5400']
config=dict(kind='native-v41-denovo-ctx8k-differential-acceptance',source_commit=parameters['source_commit'],model=str(model),tensor_parallel=8,expert_parallel=8,variants=['target','dspark','hybrid'],all_variants_same_allocation=True,temperature=0,server_random_seed=42,dataset_manifest=parameters['dataset_manifest'],frozen_input_files=parameters['input_files'],input_lengths=parameters['input_lengths'],count=parameters['count'],ctx_bin_width=parameters['ctx_bin_width'],bin_counts=parameters['bin_counts'],exclusions=parameters['exclusions'],context_length=69632,max_total_tokens=98304,chunked_prefill_size=4096,max_prefill_tokens=4096,max_new_tokens=512,concurrency=1,warmup_requests=1,hybrid_extra_slots_per_request=15,launch_timeout_seconds=5400,deepgemm_fast_warmup=True,calibrator_reused=True,calibrator_sha256=parameters['calibrator_sha256'],kernel_cache=settings,entrypoint_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),argv=argv)
Path(os.environ['RUN_DIR'],'config.yaml').write_text(json.dumps(config,indent=2)+'\n')
os.execv(sys.executable,argv)
'''
compile(wrapper, "denovo-ctx8k-gpu-command", "exec")
command = ["python3", "-c", wrapper]
preflight = ["python3", source + "/acceptance/hybrid-spark-v41-20261112/long_context_acceptance.py",
    "--preflight-only", "--output-dir", root + "/control/cpu-preflight", "--runtime-bundle",
    source + "/patches/sglang/v41-hybrid-spark-38d9e4a3fe", "--model", model, "--calibrator", calibrator,
    "--prompts", frozen + "/measured-prompts.jsonl", "--dataset-manifest", frozen + "/inputs.json",
    "--launch-timeout-seconds", "5400"]
inputs = dict(control_root=root, run_dir=run,
    prior_run="/mnt/work/shom/training_runs/hybrid-v41-denovo64k-f338f21-r1",
    prior_uuid="b3a6524a-4a2b-47b5-97a7-9db1b306ede4", prior_terminal_phase="Failed",
    source_base="/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo64k-r1/source", source_commit=commit,
    skill_base="/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo64k-r1/yicloud-skill", skill_commit=skill_commit,
    skill_sync_receipt=dict(commit=skill_commit, branch="main", clean=True, fetched_remote=True),
    data_parts=[{key:part[key] for key in ("path", "bytes", "sha256")} for part in transfer["parts"]],
    data_archive_sha256=transfer["archive_sha256"], input_files=transfer["frozen_files"],
    gpu_payload=gpu, gpu_command=command, cpu_preflight_command=preflight,
    preflight_environment=dict(PYTHONPATH=spec["Env"]["PYTHONPATH"]))
for label, name in (("source", "denovo-ctx8k-r1-source-delta.bundle"), ("skill", "ctx64k-r1-skill-delta.bundle")):
    raw = (base / name).read_bytes()
    if label == "source":
        source_transfer = json.loads((base / "denovo-ctx8k-r1-source-transfer-plan.json").read_text())
        assert source_transfer["sha256"] == hashlib.sha256(raw).hexdigest()
        inputs[label + "_bundle_parts"] = [{key: part[key] for key in ("path", "bytes", "sha256")}
                                           for part in source_transfer["parts"]]
    else:
        inputs[label + "_bundle"] = base64.b64encode(raw).decode()
    inputs[label + "_bundle_sha256"] = hashlib.sha256(raw).hexdigest()
for name, value in (("gpu-payload", gpu), ("gpu-command", command), ("controller-inputs", inputs)):
    (base / ("denovo-ctx8k-r1-" + name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
encoded = base64.b64encode(json.dumps(inputs, separators=(",", ":")).encode()).decode()
control_template = (base / "denovo-ctx8k-r1-control-template.py").read_text()
bootstrap = """import base64,hashlib,sys
raw=base64.b64decode(sys.argv[1])
assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
sys.argv=[sys.argv[0],''.join(sys.argv[3:])]
exec(compile(raw,'denovo-ctx8k-r1-control-template.py','exec'))
"""
controller = json.loads((base / "full-r5-control-payload.json").read_text())
controller["Name"] = "hybrid-v41-denovo-ctx8k-r1-control"
control_spec = controller["TaskSpecs"]["t0"]
control_spec.update(CPU="8", Memory="32Gi", GPU="0", MaxRunningDuration="260m", Env={})
control_spec["Command"] = ["python3", "-c", bootstrap, base64.b64encode(control_template.encode()).decode(),
    hashlib.sha256(control_template.encode()).hexdigest(),
    *[encoded[offset:offset + 60000] for offset in range(0, len(encoded), 60000)]]
(base / "denovo-ctx8k-r1-control-payload.json").write_text(json.dumps(controller, indent=2) + "\n")
observer = json.loads((base / "full-r5-observer-payload.json").read_text())
observer["Name"] = "hybrid-v41-denovo-ctx8k-r1-observer"
observer["TaskSpecs"]["t0"]["Command"] = ["python3", "-c", (base / "denovo-ctx8k-r1-observer-template.py").read_text(), run]
(base / "denovo-ctx8k-r1-observer-payload.json").write_text(json.dumps(observer, indent=2) + "\n")
report = dict(source_commit=commit, source_base_commit=source_base_commit, source_bundle_sha256=inputs["source_bundle_sha256"],
    source_bundle_bytes=(base / "denovo-ctx8k-r1-source-delta.bundle").stat().st_size,
    skill_commit=skill_commit, skill_bundle_sha256=inputs["skill_bundle_sha256"],
    controller_payload_bytes=(base / "denovo-ctx8k-r1-control-payload.json").stat().st_size,
    largest_command_argument=max(len(arg.encode()) for arg in control_spec["Command"]),
    run_dir=run, control_root=root, preflight_command=preflight, input_files=inputs["input_files"],
    data_archive_sha256=inputs["data_archive_sha256"], input_lengths=lengths, bin_counts=bin_counts,
    measured_requests=len(rows), excluded_instance_bin_pairs=len(manifest["exclusions"]),
    gpu_resources={key: spec[key] for key in ("GPU", "CPU", "Memory", "Replicas", "Image", "PositiveTags", "MaxRunningDuration")})
assert report["largest_command_argument"] <= 60000
assert report["controller_payload_bytes"] < 220000
(base / "denovo-ctx8k-r1-preparation-intent.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
