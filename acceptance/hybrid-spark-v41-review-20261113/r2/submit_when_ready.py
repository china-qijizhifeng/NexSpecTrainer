"""Launch the reviewed controller after r1's GPU release, overlapping CPU receipt transfer."""
import json
import os
from pathlib import Path
import subprocess
import time


HERE = Path(__file__).resolve().parent
CLI = '/Users/shom/yicloud-skill/scripts/yicloud_api.py'
CREDENTIALS = '/Users/shom/Documents/base-remote-mac/yicloud-access-key.md'
ENV = {k: v for k, v in os.environ.items() if k.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
TERMINAL = {'Succeeded', 'Failed', 'Stopped', 'Cancelled', 'Deleted'}
for tick in range(240):
    status = json.loads((HERE.parent / 'r1/latest-status.json').read_text())
    gpu = status['jobs'].get('gpu', {})
    reconciliation = (HERE.parent / 'r1/control-combined.log').read_text()
    if gpu.get('phase') in TERMINAL and gpu.get('replicas') and all(
        replica['Phase'] in TERMINAL for replica in gpu['replicas']) and '\"terminal\": true' in reconciliation:
        assert status['jobs']['gpu']['job_id'] == 'j-1794561219-676486'
        assert status['jobs']['gpu']['phase'] == 'Succeeded', 'r1 failed; inspect before launching another run'
        print('R1_RELEASED', json.dumps(status), flush=True)
        break
    time.sleep(10)
else:
    raise TimeoutError('r1 did not reach a fully collected terminal state')

payload = json.loads((HERE / 'control-payload.json').read_text())
plan = json.loads((HERE / 'control-reviewed-plan.json').read_text())
assert plan['body'] == payload
identity_path = HERE / 'identities.json'
identity = json.loads(identity_path.read_text())
assert set(identity['jobs']) == {'observer'}
argv = ['python3', CLI, 'job', 'v1alpha1', 'CreateJob', '--method', 'POST',
        '--body-file', str(HERE / 'control-payload.json'), '--credentials-file', CREDENTIALS,
        '--non-training-reason', 'CPU-only transport, managed submission/reconciliation and shared-file observation; executes no model or benchmark',
        '--execute']
response = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
(HERE / 'control-created.json').write_text(response.stdout)
(HERE / 'control-created.stderr').write_text(response.stderr)
if response.returncode:
    raise RuntimeError('uncertain CPU submission; inspect saved response before retry: ' + response.stderr[-1000:])
record = json.loads(response.stdout)
assert record['Code'] == 0
job = record['Data']['JobId']
identity['jobs']['control'] = job
identity_path.write_text(json.dumps(identity, indent=2) + '\n')
print('R2_CONTROLLER_SUBMITTED', job, flush=True)
argv = ['python3', CLI, 'job', 'v1alpha1', 'GetJob', '--query', 'Project=fdj-infra',
        '--query', 'JobId=' + job, '--credentials-file', CREDENTIALS]
response = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
(HERE / 'control-GetJob.json').write_text(response.stdout)
assert response.returncode == 0
record = json.loads(response.stdout)
assert record['Code'] == 0 and record['Data']['Name'] == payload['Name']
with (HERE / 'monitor.stdout').open('x') as output, (HERE / 'monitor.stderr').open('x') as error:
    subprocess.run(['python3', str(HERE / 'monitor.py'), str(identity_path)],
                   stdout=output, stderr=error, check=True)
print('R2_MONITOR_COMPLETE', flush=True)
