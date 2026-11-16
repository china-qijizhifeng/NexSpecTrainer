"""Instantiate the reviewed 64K platform templates; does not call an API."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess


base = Path(__file__).resolve().parent
commit = "edea5d4e4355eb0f2c1a4c6d051f91c5d5513de3"
skill_commit = "1ba7959d6a2b839205781ef9c99255df220e2cf2"
root = "/mnt/work/shom/hybrid-spark-native-v41-20261112-ctx64k-r1"
source = root + "/source"
run = "/mnt/work/shom/training_runs/hybrid-v41-64k-edea5d4-r1"
model = "/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
calibrator = "/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model/nsp/runs/ca_d62dff735e3b41e6b3e1b08a/attempts/0001/ngram-calibrator.json"
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == commit
gpu = json.loads((base / "full-r5-payload.json").read_text())
gpu["Name"] = "hybrid-v41-64k-differential"
spec = gpu["TaskSpecs"]["t0"]
spec["Env"]["PYTHONPATH"] = source + ":/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile"
spec["Command"] = ["true"]
assert [spec[key] for key in ("GPU", "CPU", "Memory", "Replicas")] == ["8", "64", "640Gi", 1]
wrapper = """import hashlib,json,os,runpy,subprocess,sys
from pathlib import Path
workspace=Path(os.environ['WORKSPACE'])
script=workspace/'acceptance/hybrid-spark-v41-20261112/long_context_acceptance.py'
model=Path('/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')
bundle=workspace/'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
cache=runpy.run_path(str(workspace/'scripts/with_kernel_cache.py'))
settings,directories=cache['cache_environment'](Path('/mnt/work/shom/training_runs/hybrid-v41-full-0fdd86e-r2/cache'),'sglang-03a08910-sm90',dict(os.environ))
for path in set(directories.values()):
 if path:Path(path).mkdir(parents=True,exist_ok=True)
os.environ.update(settings)
inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,driver_version','--format=csv,noheader'],text=True)
rows=[line.strip() for line in inventory.splitlines() if line.strip()]
Path(os.environ['RUN_DIR'],'gpu-inventory.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\\n')
assert len(rows)==8 and all('H200' in row for row in rows),'expected eight actual H200 GPUs'
argv=[sys.executable,str(script),'--runtime-bundle',str(bundle),'--model',str(model),'--calibrator','/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model/nsp/runs/ca_d62dff735e3b41e6b3e1b08a/attempts/0001/ngram-calibrator.json','--launch-timeout-seconds','5400']
config=dict(kind='native-v41-64k-differential-acceptance',source_commit='edea5d4e4355eb0f2c1a4c6d051f91c5d5513de3',model=str(model),tensor_parallel=8,expert_parallel=8,variants=['target','dspark','hybrid'],all_variants_same_allocation=True,temperature=0,server_random_seed=42,input_lengths=[65535,65536,65537],context_length=69632,max_total_tokens=98304,chunked_prefill_size=4096,max_prefill_tokens=4096,max_new_tokens=512,concurrency=1,warmup_requests=1,hybrid_extra_slots_per_request=15,launch_timeout_seconds=5400,deepgemm_fast_warmup=True,calibrator_reused=True,kernel_cache=settings,entrypoint_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),argv=argv)
Path(os.environ['RUN_DIR'],'config.yaml').write_text(json.dumps(config,indent=2)+'\\n')
os.execv(sys.executable,argv)
"""
compile(wrapper, "ctx64k-gpu-command", "exec")
command = ["python3", "-c", wrapper]
preflight = ["python3", source + "/acceptance/hybrid-spark-v41-20261112/long_context_acceptance.py",
    "--preflight-only", "--output-dir", root + "/control/cpu-preflight", "--runtime-bundle",
    source + "/patches/sglang/v41-hybrid-spark-38d9e4a3fe", "--model", model, "--calibrator", calibrator,
    "--launch-timeout-seconds", "5400"]
inputs = dict(control_root=root, run_dir=run,
    prior_run="/mnt/work/shom/training_runs/hybrid-v41-full-2b6a293-r5",
    source_base="/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r5/source", source_commit=commit,
    skill_base="/mnt/work/shom/hybrid-spark-native-v41-20261112-small/control/yicloud-skill-shallow",
    skill_commit=skill_commit,
    skill_sync_receipt=dict(commit=skill_commit, branch="main", clean=True, fetched_remote=True),
    gpu_payload=gpu, gpu_command=command, cpu_preflight_command=preflight,
    preflight_environment=dict(PYTHONPATH=spec["Env"]["PYTHONPATH"]))
for label, name in (("source", "ctx64k-r1-source-delta.bundle"), ("skill", "ctx64k-r1-skill-delta.bundle")):
    raw = (base / name).read_bytes()
    inputs[label + "_bundle"] = base64.b64encode(raw).decode()
    inputs[label + "_bundle_sha256"] = hashlib.sha256(raw).hexdigest()
for name, value in (("gpu-payload", gpu), ("gpu-command", command), ("controller-inputs", inputs)):
    (base / ("ctx64k-r1-" + name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
encoded = base64.b64encode(json.dumps(inputs, separators=(",", ":")).encode()).decode()
control_template = (base / "ctx64k-r1-control-template.py").read_text()
bootstrap = """import base64,hashlib,sys
raw=base64.b64decode(sys.argv[1])
assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
sys.argv=[sys.argv[0],''.join(sys.argv[3:])]
exec(compile(raw,'ctx64k-r1-control-template.py','exec'))
"""
controller = json.loads((base / "full-r5-control-payload.json").read_text())
controller["Name"] = "hybrid-v41-64k-r1-control"
control_spec = controller["TaskSpecs"]["t0"]
control_spec.update(CPU="8", Memory="32Gi", GPU="0", MaxRunningDuration="260m", Env={})
control_spec["Command"] = ["python3", "-c", bootstrap, base64.b64encode(control_template.encode()).decode(),
    hashlib.sha256(control_template.encode()).hexdigest(),
    *[encoded[offset:offset + 60000] for offset in range(0, len(encoded), 60000)]]
(base / "ctx64k-r1-control-payload.json").write_text(json.dumps(controller, indent=2) + "\n")
observer = json.loads((base / "full-r5-observer-payload.json").read_text())
observer["Name"] = "hybrid-v41-64k-r1-observer"
observer["TaskSpecs"]["t0"]["Command"] = ["python3", "-c", (base / "ctx64k-r1-observer-template.py").read_text(), run]
(base / "ctx64k-r1-observer-payload.json").write_text(json.dumps(observer, indent=2) + "\n")
report = dict(source_commit=commit, source_bundle_sha256=inputs["source_bundle_sha256"],
    source_bundle_bytes=(base / "ctx64k-r1-source-delta.bundle").stat().st_size,
    skill_commit=skill_commit, skill_bundle_sha256=inputs["skill_bundle_sha256"],
    controller_payload_bytes=(base / "ctx64k-r1-control-payload.json").stat().st_size,
    run_dir=run, control_root=root, preflight_command=preflight,
    gpu_resources={key: spec[key] for key in ("GPU", "CPU", "Memory", "Replicas", "Image", "PositiveTags", "MaxRunningDuration")})
(base / "ctx64k-r1-preparation-intent.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
