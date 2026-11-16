import base64,hashlib,json,os,subprocess,sys
from pathlib import Path
data=json.loads(base64.b64decode(''.join(sys.argv[1:])))
root=Path('/mnt/work/shom/hybrid-spark-native-v41-20261112-small')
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

base=Path('/mnt/work/shom')
candidates=[]
for parent in base.iterdir():
 if parent.is_dir():
  for relative in ['yicloud-skill','control/yicloud-skill','ops/yicloud-skill']:
   candidate=parent/relative
   if candidate.is_dir():candidates.append(str(candidate))
  if 'yicloud' in parent.name or 'skill' in parent.name:candidates.append(str(parent))
receipt=dict(root=str(root),source=str(source),commit=data['commit'],source_clean=True,skill_candidates=sorted(set(candidates)))
(control/'materialized-source.json').write_text(json.dumps(receipt,indent=2)+chr(10))
print('SOURCE_BOOTSTRAP_RECEIPT',json.dumps(receipt),flush=True)
