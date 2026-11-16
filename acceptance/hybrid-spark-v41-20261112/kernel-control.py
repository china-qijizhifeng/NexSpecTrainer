import json,os,subprocess,sys,tarfile,base64,io,hashlib
from pathlib import Path
root=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-small')
control=root/'control';skill=control/'yicloud-skill'
run=Path('/mnt/work/shom/training_runs/hybrid-v41-kernel-native-3c6626d-r1')
env=os.environ.copy()
for name,file in [('YICLOUD_PUBLIC_KEY','/.auth/accesskey_id'),('YICLOUD_SECRET_KEY','/.auth/accesskey_secret')]:
 if not env.get(name):
  path=Path(file)
  if not path.is_file():raise RuntimeError('platform credential file is unavailable: '+file)
  env[name]=path.read_text().strip()
def call(argv,label):
 print('CONTROL_COMMAND',json.dumps(argv),flush=True)
 result=subprocess.run(argv,env=env,capture_output=True,text=True)
 (control/(label+'.stdout')).write_text(result.stdout);(control/(label+'.stderr')).write_text(result.stderr)
 print(result.stdout,flush=True);print(result.stderr,file=sys.stderr,flush=True)
 if result.returncode:raise RuntimeError(label+' failed with exit '+str(result.returncode))
 return result.stdout
head=call(['git','-C',str(skill),'rev-parse','HEAD'],'skill-head').strip()
if head!='f97044f244c6bce3dc45e4dcdf568adf92562d21':raise RuntimeError('skill version drift')
if call(['git','-C',str(skill),'status','--porcelain=v1','--untracked-files=all'],'skill-clean').strip():raise RuntimeError('skill checkout is dirty')
print('LOCAL_VERIFIED_SKILL',json.dumps(dict(commit=head,local_sync='f97044f244c6bce3dc45e4dcdf568adf92562d21',source='hash-verified toolchain bundle; no GitHub credentials transferred')),flush=True)
cli=skill/'scripts/training_run.py'
command=['bash', '-lc', 'set -euo pipefail; export PYTHONPATH="$WORKSPACE:/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages:/opt/nexspec/overlay:/opt/nexspec/tile"; bash acceptance/hybrid-spark-v41-20261112/run_kernel.sh && python3 tests/gpu/hybrid_native_verify_acceptance.py --output "$RUN_DIR/native-verify-results.json"']
(control/'kernel-native-command.json').write_text(json.dumps(command))
call(['python3',str(cli),'prepare','--workload-kind','module','--repo',str(root/'source'),'--source-ref','3c6626db72e6688943457a38043de4102f73a747','--runs-root',str(run.parent),'--run-name',run.name,'--payload-file',str(control/'kernel-payload.json'),'--command-file',str(control/'kernel-native-command.json'),'--label','hybrid-v41-kernel'],'kernel-native-prepare')
plan=call(['python3',str(cli),'submit','--run',str(run),'--direct'],'kernel-reviewed-plan')
plan=json.loads(plan)
if plan['body']['QuotaGroup']!='nex_bp' or plan['body']['TaskSpecs']['t0']['GPU']!='1':raise RuntimeError('kernel allocation drift')

call(['python3',str(cli),'submit','--run',str(run),'--direct','--execute'],'kernel-submission')
try:
 call(['python3',str(cli),'reconcile',str(run),'--direct','--watch','--poll-interval','20','--execute'],'kernel-reconciliation')
finally:
 records={}
 for path in [run/'run.json',*run.glob('*.json'),*run.glob('logs/*')]:
  if path.is_file() and path.stat().st_size<2000000:
   records[str(path.relative_to(run))]=base64.b64encode(path.read_bytes()).decode()
 encoded=base64.b64encode(json.dumps(records,separators=(',',':')).encode()).decode()
 print('KERNEL_RECEIPTS_BEGIN',flush=True)
 for index in range(0,len(encoded),6000):print(encoded[index:index+6000],flush=True)
 print('KERNEL_RECEIPTS_END',flush=True)
