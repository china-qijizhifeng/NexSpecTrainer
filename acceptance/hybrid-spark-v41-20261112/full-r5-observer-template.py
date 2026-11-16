import hashlib,json,time
from pathlib import Path
run=Path('/mnt/work/shom/training_runs/hybrid-v41-full-__R5_SHORT_COMMIT__-r5')
positions={};seen={}
for tick in range(1040):
 for path in sorted(run.glob('full-model/*/server.log')):
  raw=path.read_text(errors='replace');offset=positions.get(str(path),0)
  if len(raw)>offset:
   delta=raw[offset:];positions[str(path)]=len(raw)
   print('SERVER_LOG_FILE',str(path),flush=True)
   progress=[];lines=[]
   for line in delta.splitlines():
    if any(marker in line for marker in ['DeepGEMM warmup:','[AutoTuner]: Tuning','TensorRT-LLM][INFO]']) and not any(marker in line for marker in ['ERROR','Exception','Traceback','RuntimeError']):progress.append(line)
    else:lines.append(line)
   if progress:print('WARMUP_PROGRESS',progress[-1],flush=True)
   if lines:print('\n'.join(lines)[-35000:],flush=True)
 for pattern in ['config.yaml','full-model/*/readiness.json','full-model/*/server-info.json','full-model/*/summary.json','full-model/*/diagnostics/summary.json','full-model/long-commits.json','full-model/baseline-reuse.json','full-model/summary.json','full-model/target-vs-*.json','full-model/dspark-vs-*.json','full-model/nsp/runs/*/run.json','full-model/nsp/runs/*/attempts/*/status.json','full-model/nsp/runs/*/attempts/*/results.json','logs/runtime-finished-replica-0.json']:
  for path in sorted(run.glob(pattern)):
   raw=path.read_text()
   if seen.get(str(path))!=raw:
    seen[str(path)]=raw
    if path.name=='server-info.json':print('SERVER_READY',str(path),flush=True)
    elif path.name=='status.json':
     status=json.loads(raw);print('NSP_STATUS',str(path),json.dumps({key:status.get(key) for key in ['state','started_at','finished_at','exit_code','error']}),flush=True)
    elif path.name=='config.yaml':
     config=json.loads(raw);print('CONFIG_VALID',json.dumps(dict(sha256=hashlib.sha256(raw.encode()).hexdigest(),launch_timeout_seconds=config['launch_timeout_seconds'],deepgemm_fast_warmup=config['deepgemm_fast_warmup'],kernel_cache=config['kernel_cache'])),flush=True)
    else:print('ARTIFACT_STATUS',str(path),raw[:12000],flush=True)
 if (run/'logs/runtime-finished-replica-0.json').is_file():print('OBSERVER_FINISHED',flush=True);break
 time.sleep(15)
else:raise TimeoutError('file observer expired')
