import json,time
from pathlib import Path
run=Path('/mnt/work/shom/training_runs/hybrid-v41-full-7018bd1-r1')
positions={};seen={}
for tick in range(660):
 for path in sorted(run.glob('full-model/*/server.log')):
  text=path.read_text(errors='replace');offset=positions.get(str(path),0)
  if len(text)>offset:
   delta=text[offset:];positions[str(path)]=len(text)
   print('SERVER_LOG_FILE',str(path),flush=True)
   print(delta[-30000:],flush=True)
 for pattern in ['full-model/*/readiness.json','full-model/*/server-info.json','full-model/*/summary.json','full-model/summary.json','full-model/target-vs-*.json','full-model/dspark-vs-*.json','full-model/nsp/runs/*/run.json','logs/runtime-finished-replica-0.json']:
  for path in sorted(run.glob(pattern)):
   raw=path.read_text()
   if seen.get(str(path))!=raw:
    seen[str(path)]=raw
    if path.name=='server-info.json':print('SERVER_READY',str(path),flush=True)
    else:print('ARTIFACT_STATUS',str(path),raw[:8000],flush=True)
 if (run/'logs/runtime-finished-replica-0.json').is_file():
  print('OBSERVER_FINISHED',flush=True);break
 time.sleep(15)
else:raise TimeoutError('file observer expired')
