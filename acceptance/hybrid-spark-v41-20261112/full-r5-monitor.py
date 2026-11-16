"""Relay this acceptance's exact API identities; never submits or mutates jobs."""
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import time

BASE = Path(__file__).resolve().parent
CLI = '/Users/shom/yicloud-skill/scripts/yicloud_api.py'
CREDENTIALS = '/Users/shom/Documents/base-remote-mac/yicloud-access-key.md'
IDS = dict(control='j-1794486635-862619', observer='j-1794486784-536689', gpu='j-1794486677-162329')
STARTS = {key: 1794486620000000000 for key in IDS}
TERMINAL = {'Succeeded', 'Failed', 'Stopped', 'Cancelled', 'Deleted'}
ENV = {key: value for key, value in os.environ.items() if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
combined = {key: [] for key in IDS}
last_status = {}
collected = False

def api(action, job, queries=None):
    argv = ['python3', CLI, 'job', 'v1alpha1', action, '--query', 'Project=fdj-infra', '--query', 'JobId=' + job, '--credentials-file', CREDENTIALS]
    for key, value in (queries or {}).items():
        argv += ['--query', key + '=' + str(value)]
    result = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=50)
    if result.returncode:
        raise RuntimeError(action + ' ' + job + ': ' + result.stderr[-1000:])
    value = json.loads(result.stdout)
    if value.get('Code') != 0:
        raise RuntimeError(action + ' ' + job + ': ' + str(value)[:1000])
    return value

for tick in range(520):
    queries = []
    for kind, job in list(IDS.items()):
        queries.append((kind, 'GetJob', job, None))
        queries.append((kind, 'ListJobReplicas', job, None))
        if kind != 'gpu':
            queries.append((kind, 'GetLogs', job, dict(Start=STARTS[kind], End=time.time_ns(), Limit=4000)))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(api, action, job, query): (kind, action) for kind, action, job, query in queries}
        for future in concurrent.futures.as_completed(pending):
            kind, action = pending[future]
            try:
                value = future.result()
            except Exception as error:
                print('API_OBSERVATION_ERROR', kind, action, str(error), flush=True)
                continue
            results[(kind, action)] = value
            suffix = f'poll-{tick:03d}' if action == 'GetLogs' else action
            (BASE / f'full-r5-{kind}-{suffix}.json').write_text(json.dumps(value, indent=2) + '\n')
    for kind in ['control', 'observer']:
        value = results.get((kind, 'GetLogs'))
        if value is None:
            continue
        items = sorted(value['Data'].get('Items', []), key=lambda item: int(item['Timestamp']))
        if items:
            STARTS[kind] = max(int(item['Timestamp']) for item in items) + 1
        lines = [item['Line'].split(' >> ', 1)[-1] for item in items]
        combined[kind].extend(lines)
        (BASE / f'full-r5-{kind}-combined.log').write_text('\n'.join(combined[kind]) + '\n')
        if kind == 'control' and 'gpu' not in IDS:
            for line in lines:
                matches = re.findall(r'"(?:JobId|job_id)"\s*:\s*"(j-\d+-\d+)"', line)
                for match in matches:
                    if match not in IDS.values() and match not in {'j-1794480511-583250', 'j-1794484331-882821'}:
                        IDS['gpu'] = match
                        print('GPU_IDENTITY', match, flush=True)
        markers = ['PREVIOUS_FULL_FAILURE_RETAINED', 'SOURCE_RECEIPT', 'LOCAL_VERIFIED_SKILL', 'Traceback', 'RuntimeError', 'AttributeError', 'TypeError', 'ValueError', 'ERROR', 'SERVER_READY', 'NSP_STATUS', 'WARMUP_PROGRESS', 'ARTIFACT_STATUS', 'CONFIG_VALID', 'OBSERVER_FINISHED', 'FULL_RECEIPTS_BEGIN', 'FULL_RECEIPTS_END']
        selected = [line for line in lines if any(marker in line for marker in markers)]
        if selected:
            print('NEW_' + kind.upper(), '\n'.join(selected)[-14000:], flush=True)
    control_text = '\n'.join(combined['control'])
    if not collected and 'FULL_RECEIPTS_END' in control_text:
        encoded = control_text.split('FULL_RECEIPTS_BEGIN', 1)[1].split('FULL_RECEIPTS_END', 1)[0]
        records = json.loads(base64.b64decode(''.join(encoded.split())))
        output = BASE / 'full-r5-artifacts'
        count = 0
        for relative, data in records.items():
            target = output / relative
            if target.resolve().is_relative_to(output.resolve()):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(data))
                count += 1
            else:
                raise RuntimeError('receipt path escaped artifact directory')
        collected = True
        print('RECEIPTS_COLLECTED', count, flush=True)
    status = {}
    for kind, job in IDS.items():
        parent = results.get((kind, 'GetJob'), {}).get('Data', {})
        replica_data = results.get((kind, 'ListJobReplicas'), {}).get('Data', {})
        replicas = replica_data.get('Items', [])
        status[kind] = dict(job_id=job, phase=parent.get('Phase'), replicas=[{key: row.get(key) for key in ['Name', 'ReplicaIndex', 'Phase', 'NodeName']} for row in replicas])
    snapshot = dict(timestamp=time.time(), jobs=status, receipts_collected=collected)
    (BASE / 'full-r5-latest-status.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    if status != last_status:
        print('PLATFORM_STATUS', json.dumps(status), flush=True)
        last_status = status
    all_terminal = all(row['phase'] in TERMINAL and len(row['replicas']) == 1 and row['replicas'][0]['Phase'] in TERMINAL for row in status.values())
    if 'gpu' in IDS and all_terminal and collected:
        print('MONITOR_COMPLETE', json.dumps(snapshot), flush=True)
        break
    if 'gpu' not in IDS and status.get('control', {}).get('phase') in TERMINAL:
        raise RuntimeError('controller terminated before a GPU identity; inspect its persistent combined log')
    time.sleep(30)
else:
    raise TimeoutError('bounded acceptance monitor expired; managed remote reconciler may still be active')
