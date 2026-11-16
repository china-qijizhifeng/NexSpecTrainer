import hashlib,json,os,subprocess
from pathlib import Path
root=Path('/mnt/work/shom/dspark-v41-denovo-migration-20261104/full-data')
expected=[{'path': 'inputs-manifest.json', 'bytes': 9454207, 'sha256': '0f25505d4abd2b200d091c11ddd152ac3a481db0b3b44f7f9c72d8c4250e3b1f'}, {'path': 'samples-w0.jsonl.gz', 'bytes': 155529276, 'sha256': '86df688d412cede54c6bc47b0c60b574cbdd8a36aab6d025b1ab2e39289b897a'}, {'path': 'samples-w1.jsonl.gz', 'bytes': 155725325, 'sha256': 'e03361848e77b02c5ada32f74c9d9f16fea989dbe196fbe56b1e37a5869a98bb'}, {'path': 'samples-w2.jsonl.gz', 'bytes': 155773046, 'sha256': 'd1bb8ce6781685aad1fabcb46dc97b7fe080551c1fcfadb977840d6f62417758'}, {'path': 'samples-w3.jsonl.gz', 'bytes': 155861482, 'sha256': '4b578e365682145fd174b7fce95deeb82fdc050becddc48f24b0beb2720aa006'}]
receipt=dict(root=str(root),directory_exists=root.is_dir(),readable=os.access(root,os.R_OK),files=[])
for item in expected:
 path=root/item['path'];h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 actual=dict(path=item['path'],bytes=path.stat().st_size,sha256=h.hexdigest())
 actual['matches']=actual['bytes']==item['bytes'] and actual['sha256']==item['sha256']
 receipt['files'].append(actual)
transfer=root/'transfer-manifest.json';receipt['transfer_manifest_readable']=transfer.is_file() and os.access(transfer,os.R_OK)
mount=subprocess.run(['findmnt','-T',str(root),'-J','-o','TARGET,SOURCE,FSTYPE'],capture_output=True,text=True)
receipt['mount']=json.loads(mount.stdout) if mount.returncode==0 else dict(error=mount.stderr.strip())
receipt['shared_model_config_readable']=os.access('/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/config.json',os.R_OK)
receipt['passed']=all(x['matches'] for x in receipt['files']) and receipt['readable']
print(json.dumps(receipt,indent=2),flush=True)
assert receipt['passed']
