import base64,hashlib,json,os,subprocess,sys
from pathlib import Path
data=json.loads(base64.b64decode(''.join(sys.argv[1:])))
root=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-cpu')
root.mkdir(exist_ok=False)
control=root/'control';control.mkdir()
for name,item in data['files'].items():
 raw=base64.b64decode(item['data']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
 (control/name).write_bytes(raw)
old=Path('/mnt/work/shom/nexspec-context-followup-20261110-r1/source')
def call(argv):
 print('CONTROL_COMMAND',json.dumps(argv),flush=True)
 return subprocess.check_output(argv,text=True)
call(['git','-c','safe.directory='+str(old),'-C',str(old),'cat-file','-e','8124d909f957c9cf97cb1d602165692a6b039860^{commit}'])
source=root/'source'
print(call(['git','-c','safe.directory='+str(old),'clone','--no-hardlinks','--no-checkout',str(old),str(source)]),flush=True)
print(call(['git','-C',str(source),'fetch',str(control/'source.bundle'),'HEAD']),flush=True)
print(call(['git','-C',str(source),'checkout','--detach',data['commit']]),flush=True)
assert not call(['git','-C',str(source),'status','--porcelain=v1','--untracked-files=all']).strip()
skill=control/'yicloud-skill'
print(call(['git','clone',str(control/'skill.bundle'),str(skill)]),flush=True)
assert call(['git','-C',str(skill),'rev-parse','HEAD']).strip()==data['skill_commit']
assert not call(['git','-C',str(skill),'status','--porcelain=v1','--untracked-files=all']).strip()
for name,value in [('kernel-payload.json',data['kernel_payload']),('kernel-command.json',data['kernel_command'])]:
 (control/name).write_text(json.dumps(value,indent=2)+'\n')
run=Path('/mnt/work/shom/training_runs/hybrid-v41-kernel-'+data['commit'][:7]+'-r1')
cli=skill/'scripts/training_run.py'
print(call(['python3',str(cli),'prepare','--workload-kind','module','--repo',str(source),'--source-ref',data['commit'],'--runs-root',str(run.parent),'--run-name',run.name,'--payload-file',str(control/'kernel-payload.json'),'--command-file',str(control/'kernel-command.json'),'--label','hybrid-v41-kernel']),flush=True)
plan=call(['python3',str(cli),'submit','--run',str(run)])
(control/'kernel-dry-run.json').write_text(plan)
print('KERNEL_DRY_RUN_BEGIN',flush=True);print(plan,flush=True);print('KERNEL_DRY_RUN_END',flush=True)
receipt=dict(root=str(root),source=str(source),commit=data['commit'],skill_commit=data['skill_commit'],run=str(run),source_clean=True)
(control/'materialized.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('BOOTSTRAP_RECEIPT',json.dumps(receipt),flush=True)
