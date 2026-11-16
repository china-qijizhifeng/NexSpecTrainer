import base64,hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r5');root.mkdir(exist_ok=False)
control=root/'control';control.mkdir()
old=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r4/source')
previous=Path('/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4')
prior=json.loads((previous/'run.json').read_text())
if prior['uuid']!='41a0c650-2df2-4039-8f4a-295e7f93900a' or prior['yicloud'].get('terminal_phase')!='Failed':raise RuntimeError('previous full run not released Failed')
print('PREVIOUS_FULL_FAILURE_RETAINED',prior['uuid'],prior['yicloud']['terminal_reconciled_at'],flush=True)
raw=base64.b64decode(sys.argv[1])
if hashlib.sha256(raw).hexdigest()!=sys.argv[2]:raise RuntimeError('source delta hash mismatch')
bundle=control/'source-delta.bundle';bundle.write_bytes(raw)
source=root/'source'
subprocess.run(['git','clone','--no-hardlinks','--no-checkout',str(old),str(source)],check=True)
subprocess.run(['git','-C',str(source),'fetch',str(bundle),'HEAD'],check=True)
subprocess.run(['git','-C',str(source),'checkout','--detach','2b6a293637efc40d2834a21af6c87580b13f9498'],check=True)
status=subprocess.check_output(['git','-C',str(source),'status','--porcelain=v1','--untracked-files=all'],text=True)
if status.strip():raise RuntimeError('source is dirty')
print('FULL_R5_SOURCE_RECEIPT',json.dumps(dict(source=str(source),commit='2b6a293637efc40d2834a21af6c87580b13f9498',clean=True,delta_sha256=sys.argv[2])),flush=True)
skill=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-small/control/yicloud-skill-shallow')
run=Path('/mnt/work/shom/training_runs/hybrid-v41-full-2b6a293-r5')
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
(control/'full-payload.json').write_text('{"Name": "hybrid-v41-full-model", "Project": "fdj-infra", "ZoneId": "cn-shanghai-a", "QuotaGroup": "nex_bp", "Priority": "9", "Qos": "Guaranteed", "UsePrivateMachine": true, "JobType": "normal", "RestartPolicy": "Never", "BackoffLimit": 1, "TaskSpecs": {"t0": {"Replicas": 1, "CPU": "64", "Memory": "640Gi", "GPU": "8", "Image": "registry.gate.yicloud.com.cn/fdj-infra/nexspec-sglang:v41-c6da252c6837-20261104@sha256:03a08910ead2720094402c9bc36fa896611a60e48b6ffb026f0ca6be3a9fd298", "PositiveTags": ["feature/gpfs=yes", "H200"], "Command": ["true"], "MountGPFS": "gpfs://gpfs1/bp-data-pvc:/mnt/work;gpfs://gpfs1/shared-model-weight:/gpfs/shared-model-weight", "RootfsSource": {"Kind": "image"}, "UpdatePolicy": "Active", "RestartPolicy": "Never", "MaxRunningDuration": "240m", "Env": {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8", "PYTHONPATH": "/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r5/source:/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile"}}}}')
(control/'full-command.json').write_text('["python3", "-c", "import hashlib,json,os,runpy,sys\\nfrom pathlib import Path\\nworkspace=Path(os.environ[\'WORKSPACE\'])\\nmodel=Path(\'/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017\')\\nscript=workspace/\'acceptance/hybrid-spark-v41-20261112/full_model_acceptance.py\'\\nbundle=workspace/\'patches/sglang/v41-hybrid-spark-38d9e4a3fe\'\\ncache_module=runpy.run_path(str(workspace/\'scripts/with_kernel_cache.py\'))\\ncache_settings,cache_directories=cache_module[\'cache_environment\'](Path(\'/mnt/work/shom/training_runs/hybrid-v41-full-0fdd86e-r2/cache\'),\'sglang-03a08910-sm90\',dict(os.environ))\\nfor path in set(cache_directories.values()):\\n if path:Path(path).mkdir(parents=True,exist_ok=True)\\nos.environ.update(cache_settings)\\nargv=[sys.executable,str(script),\'--runtime-bundle\',str(bundle),\'--model\',str(model),\'--launch-timeout-seconds\',\'5400\',\'--baseline-dir\',\'/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model\',\'--baseline-source\',\'/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r4/source\']\\nconfig=dict(kind=\'native-v41-differential-acceptance\',model=str(model),tensor_parallel=8,expert_parallel=8,variants=[\'hybrid\'],reused_baseline=dict(run_uuid=\'41a0c650-2df2-4039-8f4a-295e7f93900a\',source_commit=\'d834b94fef28086490c7c62e3ee5cfc250fcf45d\',variants=[\'target\',\'dspark\'],different_allocation=True,throughput_comparison=False),temperature=0,server_random_seed=42,max_new_tokens=256,concurrency=4,hybrid_extra_slots_per_request=15,launch_timeout_seconds=5400,deepgemm_fast_warmup=True,diagnostics=dict(original_reasoning_repeats=2,fixed_prefix_repeats=2,concurrency=1,seed=58,outside_measurement=True),kernel_cache_reused_from=\'aa335087-ea2c-4099-aaed-f8da736e4e8b\',kernel_cache=cache_settings,baseline_dir=\'/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model\',baseline_source=\'/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r4/source\',entrypoint_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),argv=argv)\\nPath(os.environ[\'RUN_DIR\'],\'config.yaml\').write_text(json.dumps(config,indent=2)+\'\\\\n\')\\nos.execv(sys.executable,argv)\\n"]')
skill_head=subprocess.check_output(['git','-C',str(skill),'rev-parse','HEAD'],text=True).strip()
skill_branch=subprocess.check_output(['git','-C',str(skill),'branch','--show-current'],text=True).strip()
skill_status=subprocess.check_output(['git','-C',str(skill),'status','--porcelain=v1','--untracked-files=all'],text=True)
if skill_head!='f97044f244c6bce3dc45e4dcdf568adf92562d21' or skill_branch!='main' or skill_status.strip():raise RuntimeError('shared skill version/branch/clean check failed')
print('LOCAL_VERIFIED_SKILL',json.dumps(dict(commit=skill_head,branch=skill_branch,clean=True,local_sync='f97044f244c6bce3dc45e4dcdf568adf92562d21',source='previously hash-verified shared toolchain; current invocation fetched origin/main locally')),flush=True)
(control/'cpu-preflight.py').write_text("import hashlib,json,os,sys\nfrom pathlib import Path\nsource=Path(sys.argv[1]);control=Path(sys.argv[2])\nmodel=Path('/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017')\nindex=model/'model.safetensors.index.json'\nraw=index.read_bytes();weights=json.loads(raw)['weight_map']\nconfidence={name:shard for name,shard in weights.items() if 'confidence_head.' in name}\nreceipt=dict(model=str(model),model_index_sha256=hashlib.sha256(raw).hexdigest(),confidence_weights=confidence,confidence_weight_count=len(confidence),read_scope='index keys and referenced shard paths only; no model weights loaded')\n(control/'confidence-index-preflight.json').write_text(json.dumps(receipt,indent=2)+'\\n')\nprint('CONFIDENCE_INDEX_PREFLIGHT',json.dumps(receipt),flush=True)\nif not confidence:raise RuntimeError('official checkpoint index contains no confidence_head weights; GPU submission withheld')\nfor shard in set(confidence.values()):\n if not (model/shard).is_file():raise FileNotFoundError('confidence shard is unavailable: '+shard)\npreflight=control/'baseline-preflight';preflight.mkdir()\nsys.path[:0]=[str(source/'acceptance/hybrid-spark-v41-20261112'),str(source)]\nfrom full_model_acceptance import prepare_prompts\nfrom baseline_reuse import reuse_baseline\nprepare_prompts(model,preflight)\noutputs,results,calibrator=reuse_baseline(Path('/mnt/work/shom/training_runs/hybrid-v41-full-d834b94-r4/full-model'),Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-full-r4/source'),preflight,source,source/'patches/sglang/v41-hybrid-spark-38d9e4a3fe',model)\nreceipt=dict(passed=True,variants=sorted(outputs),request_counts={key:len(rows) for key,rows in outputs.items()},calibrator=str(calibrator),calibrator_sha256=hashlib.sha256(calibrator.read_bytes()).hexdigest(),baseline_reuse_sha256=hashlib.sha256((preflight/'baseline-reuse.json').read_bytes()).hexdigest())\n(control/'baseline-preflight-summary.json').write_text(json.dumps(receipt,indent=2)+'\\n')\nprint('BASELINE_REUSE_CPU_PREFLIGHT',json.dumps(receipt),flush=True)\n")
preflight_env=dict(env)
preflight_env['PYTHONDONTWRITEBYTECODE']='1'
preflight_env['HF_HUB_OFFLINE']='1'
preflight_env['TRANSFORMERS_OFFLINE']='1'
preflight_env['PYTHONPATH']=str(source)+':/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile'
result=subprocess.run(['python3',str(control/'cpu-preflight.py'),str(source),str(control)],env=preflight_env,capture_output=True,text=True)
(control/'cpu-preflight.stdout').write_text(result.stdout);(control/'cpu-preflight.stderr').write_text(result.stderr)
print(result.stdout,flush=True);print(result.stderr,file=sys.stderr,flush=True)
if result.returncode:raise RuntimeError('GPU submission withheld: CPU baseline/confidence preflight failed')
cli=skill/'scripts/training_run.py'
call(['python3',str(cli),'prepare','--workload-kind','training','--repo',str(source),'--source-ref','2b6a293637efc40d2834a21af6c87580b13f9498','--runs-root',str(run.parent),'--run-name',run.name,'--retry-of',prior['uuid'],'--payload-file',str(control/'full-payload.json'),'--command-file',str(control/'full-command.json'),'--label','hybrid-v41-full'],'full-prepare')
plan=json.loads(call(['python3',str(cli),'submit','--run',str(run),'--direct'],'full-reviewed-plan'))
if plan['body']['QuotaGroup']!='nex_bp' or plan['body']['Priority']!='9' or any(plan['body']['TaskSpecs']['t0'][key]!=value for key,value in [('GPU','8'),('CPU','64'),('Memory','640Gi'),('Replicas',1)]):raise RuntimeError('full allocation drift')
call(['python3',str(cli),'submit','--run',str(run),'--direct','--execute'],'full-submission')
try:
 call(['python3',str(cli),'reconcile',str(run),'--direct','--watch','--poll-interval','20','--execute'],'full-reconciliation')
finally:
 records={}
 for receipt in [*control.glob('*.json'),*(control/'baseline-preflight').rglob('*.json')]:
  if receipt.is_file() and receipt.stat().st_size<1000000:records['control-preflight/'+str(receipt.relative_to(control))]=base64.b64encode(receipt.read_bytes()).decode()
 for path in [run/'run.json',run/'config.yaml',*run.rglob('*.json'),*run.rglob('*.jsonl'),*run.glob('logs/*'),*(run/'full-model').rglob('*.log'),*(run/'full-model').rglob('*.stdout'),*(run/'full-model').rglob('*.stderr')]:
  if path.is_file() and path.stat().st_size<1000000:records[str(path.relative_to(run))]=base64.b64encode(path.read_bytes()).decode()
 encoded=base64.b64encode(json.dumps(records,separators=(',',':')).encode()).decode()
 print('FULL_RECEIPTS_BEGIN',flush=True)
 for index in range(0,len(encoded),6000):print(encoded[index:index+6000],flush=True)
 print('FULL_RECEIPTS_END',flush=True)
