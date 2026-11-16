import concurrent.futures,json,os,re,subprocess,time
from pathlib import Path
base=Path(__file__).resolve().parent
job='j-1794486635-862619';start=1794486620000000000;combined=[]
env={k:v for k,v in os.environ.items() if k.lower() not in {'http_proxy','https_proxy','all_proxy'}}
def api(action,queries=None):
 argv=['python3','/Users/shom/yicloud-skill/scripts/yicloud_api.py','job','v1alpha1',action,'--query','Project=fdj-infra','--query','JobId='+job,'--credentials-file','/Users/shom/Documents/base-remote-mac/yicloud-access-key.md']
 for key,value in (queries or {}).items():argv+=['--query',key+'='+str(value)]
 result=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=45)
 if result.returncode:raise RuntimeError(result.stderr[-1000:])
 value=json.loads(result.stdout)
 if value.get('Code')!=0:raise RuntimeError(str(value)[:1000])
 return value
for tick in range(100):
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures={pool.submit(api,action,queries):action for action,queries in [('GetJob',None),('ListJobReplicas',None),('GetLogs',dict(Start=start,End=time.time_ns(),Limit=4000))]}
  outputs={future.result()['Code'] and 'invalid' or futures[future]:future.result() for future in concurrent.futures.as_completed(futures)}
 for action,value in outputs.items():(base/f'full-r5-preflight-{action}-{tick:03d}.json').write_text(json.dumps(value,indent=2)+'\n')
 items=outputs['GetLogs']['Data'].get('Items',[])
 if items:start=max(int(x['Timestamp']) for x in items)+1
 lines=[x['Line'].split(' >> ',1)[-1] for x in sorted(items,key=lambda x:int(x['Timestamp']))];combined.extend(lines)
 (base/'full-r5-control-preflight-combined.log').write_text('\n'.join(combined)+'\n')
 selected=[line for line in lines if any(marker in line for marker in ['PREFLIGHT','SOURCE_RECEIPT','VERIFIED_SKILL','Traceback','Error','RuntimeError','submission withheld','"uuid"','"job_id"'])]
 if selected:print('\n'.join(selected)[-10000:],flush=True)
 phase=outputs['GetJob']['Data'].get('Phase');print('PREFLIGHT_PLATFORM',phase,flush=True)
 text='\n'.join(combined)
 ids=re.findall(r'"(?:JobId|job_id)"\s*:\s*"(j-\d+-\d+)"',text)
 ids=[x for x in ids if x not in [job,'j-1794484331-882821']]
 if ids:
  (base/'full-r5-gpu-identity-early.json').write_text(json.dumps(dict(gpu_job_id=ids[-1],controller_job_id=job,start_ns=1794486620000000000),indent=2)+'\n')
  print('GPU_SUBMITTED_AFTER_CPU_PREFLIGHT',ids[-1],flush=True);break
 if phase in ['Failed','Succeeded','Stopped']:raise RuntimeError('controller ended before GPU submission; inspect preflight logs')
 time.sleep(20)
else:raise TimeoutError('CPU preflight monitor expired')
