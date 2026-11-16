import base64,json,os,subprocess,sys,time
from pathlib import Path
root=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-full')
control=root/'control'
skill=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-small/control/yicloud-skill-shallow')
previous=Path('/mnt/work/shom/training_runs/hybrid-v41-kernel-native-3c6626d-r1')
for _ in range(180):
 finished=previous/'logs/runtime-finished-replica-0.json'
 if finished.is_file():
  if json.loads(finished.read_text())['exit_code']!=0:raise RuntimeError('native kernel gate failed; full model allocation blocked')
  break
 time.sleep(10)
else:raise RuntimeError('kernel gate did not finish within 30 minutes')
for name,key in [('kernel-results.json','gpu_passed'),('native-verify-results.json','passed')]:
 if not json.loads((previous/name).read_text())[key]:raise RuntimeError('kernel acceptance failed: '+name)
print('KERNEL_GATES_PASSED',flush=True)
run=Path('/mnt/work/shom/training_runs/hybrid-v41-full-7018bd1-r1')
env=os.environ.copy()
for name,file in [('YICLOUD_PUBLIC_KEY','/.auth/accesskey_id'),('YICLOUD_SECRET_KEY','/.auth/accesskey_secret')]:
 if not env.get(name):env[name]=Path(file).read_text().strip()
def call(argv,label):
 print('CONTROL_COMMAND',json.dumps(argv),flush=True)
 result=subprocess.run(argv,env=env,capture_output=True,text=True)
 (control/(label+'.stdout')).write_text(result.stdout);(control/(label+'.stderr')).write_text(result.stderr)
 print(result.stdout,flush=True);print(result.stderr,file=sys.stderr,flush=True)
 if result.returncode:raise RuntimeError(label+' failed with exit '+str(result.returncode))
 return result.stdout
(control/'full-payload.json').write_text('{"Name": "hybrid-v41-full-model", "Project": "fdj-infra", "ZoneId": "cn-shanghai-a", "QuotaGroup": "nex_bp", "Priority": "9", "Qos": "Guaranteed", "UsePrivateMachine": true, "JobType": "normal", "RestartPolicy": "Never", "BackoffLimit": 1, "TaskSpecs": {"t0": {"Replicas": 1, "CPU": "64", "Memory": "640Gi", "GPU": "8", "Image": "registry.gate.yicloud.com.cn/fdj-infra/nexspec-sglang:v41-c6da252c6837-20261104@sha256:03a08910ead2720094402c9bc36fa896611a60e48b6ffb026f0ca6be3a9fd298", "PositiveTags": ["feature/gpfs=yes", "H200"], "Command": ["true"], "MountGPFS": "gpfs://gpfs1/bp-data-pvc:/mnt/work;gpfs://gpfs1/shared-model-weight:/gpfs/shared-model-weight", "RootfsSource": {"Kind": "image"}, "UpdatePolicy": "Active", "RestartPolicy": "Never", "MaxRunningDuration": "180m", "Env": {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8", "PYTHONPATH": "/mnt/work/shom/hybrid-spark-native-v41-20261112-full/source:/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile"}}}}')
(control/'full-command.json').write_text('["python3", "-c", "import hashlib,json,os,sys\\nfrom pathlib import Path\\nworkspace=Path(os.environ[\'WORKSPACE\'])\\nmodel=Path(\'/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017\')\\nscript=workspace/\'acceptance/hybrid-spark-v41-20261112/full_model_acceptance.py\'\\nbundle=workspace/\'patches/sglang/v41-hybrid-spark-38d9e4a3fe\'\\nargv=[sys.executable,str(script),\'--runtime-bundle\',str(bundle),\'--model\',str(model)]\\nconfig=dict(kind=\'native-v41-differential-acceptance\',model=str(model),tensor_parallel=8,expert_parallel=8,variants=[\'target\',\'dspark\',\'hybrid\'],temperature=0,max_new_tokens=256,concurrency=4,hybrid_extra_slots_per_request=15,entrypoint_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),argv=argv)\\nPath(os.environ[\'RUN_DIR\'],\'config.yaml\').write_text(json.dumps(config,indent=2)+\'\\\\n\')\\nos.execv(sys.executable,argv)\\n"]')
cli=skill/'scripts/training_run.py'
call(['python3',str(cli),'prepare','--workload-kind','training','--repo',str(root/'source'),'--source-ref','7018bd1bc9073be03dc7052bae62ebbc9bd6948f','--runs-root',str(run.parent),'--run-name',run.name,'--payload-file',str(control/'full-payload.json'),'--command-file',str(control/'full-command.json'),'--label','hybrid-v41-full'],'full-prepare')
plan=json.loads(call(['python3',str(cli),'submit','--run',str(run),'--direct'],'full-reviewed-plan'))
if plan['body']['QuotaGroup']!='nex_bp' or plan['body']['TaskSpecs']['t0']['GPU']!='8':raise RuntimeError('full allocation drift')
call(['python3',str(cli),'submit','--run',str(run),'--direct','--execute'],'full-submission')
try:
 call(['python3',str(cli),'reconcile',str(run),'--direct','--watch','--poll-interval','20','--execute'],'full-reconciliation')
finally:
 records={}
 for path in [run/'run.json',*run.rglob('*.json'),*run.rglob('*.jsonl'),*run.glob('logs/*')]:
  if path.is_file() and path.stat().st_size<1000000:records[str(path.relative_to(run))]=base64.b64encode(path.read_bytes()).decode()
 encoded=base64.b64encode(json.dumps(records,separators=(',',':')).encode()).decode()
 print('FULL_RECEIPTS_BEGIN',flush=True)
 for index in range(0,len(encoded),6000):print(encoded[index:index+6000],flush=True)
 print('FULL_RECEIPTS_END',flush=True)
