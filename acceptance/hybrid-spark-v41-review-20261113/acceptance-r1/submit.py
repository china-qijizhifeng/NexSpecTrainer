"""Submit only the reviewed CPU transport jobs, then retain observation."""
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
CLI = '/Users/shom/yicloud-skill/scripts/yicloud_api.py'
CREDENTIALS = '/Users/shom/Documents/base-remote-mac/yicloud-access-key.md'
ENV = {key: value for key, value in os.environ.items()
       if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
identity_path = HERE / 'identities.json'
assert not identity_path.exists(), 'Inspect existing immutable identities before retrying'
identity = dict(start_timestamp_ns=time.time_ns(), jobs={})
identity_path.write_text(json.dumps(identity, indent=2) + '\n')

for kind in ('observer', 'control'):
    payload = json.loads((HERE / f'{kind}-payload.json').read_text())
    plan = json.loads((HERE / f'{kind}-reviewed-plan.json').read_text())
    assert plan['body'] == payload and plan['method'] == 'POST'
    assert all(int(task['GPU']) == 0 for task in payload['TaskSpecs'].values())
    argv = ['python3', CLI, 'job', 'v1alpha1', 'CreateJob', '--method', 'POST',
            '--body-file', str(HERE / f'{kind}-payload.json'), '--credentials-file', CREDENTIALS,
            '--non-training-reason',
            'CPU-only transport, managed submission/reconciliation and shared-file observation; executes no model or benchmark',
            '--execute']
    response = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
    (HERE / f'{kind}-created.json').write_text(response.stdout)
    (HERE / f'{kind}-created.stderr').write_text(response.stderr)
    if response.returncode:
        raise RuntimeError('Uncertain CPU submission; inspect saved response before retrying: '
                           + response.stderr[-1000:])
    record = json.loads(response.stdout)
    assert record['Code'] == 0
    job = record['Data']['JobId']
    identity['jobs'][kind] = job
    identity_path.write_text(json.dumps(identity, indent=2) + '\n')
    print('CPU_SUBMITTED', kind, job, flush=True)
    readback = subprocess.run(
        ['python3', CLI, 'job', 'v1alpha1', 'GetJob', '--query', 'Project=fdj-infra',
         '--query', 'JobId=' + job, '--credentials-file', CREDENTIALS],
        env=ENV, capture_output=True, text=True, timeout=50)
    (HERE / f'{kind}-GetJob.json').write_text(readback.stdout)
    assert readback.returncode == 0, readback.stderr[-1000:]
    actual = json.loads(readback.stdout)
    assert actual['Code'] == 0 and actual['Data']['Name'] == payload['Name']
    tasks = actual['Data']['TaskSpecs']
    for name, task in payload['TaskSpecs'].items():
        for field in ('Replicas', 'GPU', 'CPU', 'Memory', 'Image'):
            assert str(tasks[name][field]) == str(task[field]), (kind, name, field)
    print('CPU_READBACK_VERIFIED', kind, actual['Data']['Phase'], flush=True)

with (HERE / 'monitor.stdout').open('x') as output, (HERE / 'monitor.stderr').open('x') as error:
    subprocess.run(['python3', str(HERE / 'monitor.py'), str(identity_path)],
                   stdout=output, stderr=error, check=True)
print('ACCEPTANCE_MONITOR_COMPLETE', flush=True)
