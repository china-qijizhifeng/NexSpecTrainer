"""Wait for exact prior GPU reconciliation, then launch the reviewed AV run."""
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'acceptance-r1'
TERMINAL = {'Succeeded', 'Failed', 'Stopped', 'Cancelled', 'Deleted'}
assert not (HERE / 'identities.json').exists(), 'Reconcile existing identities instead of resubmitting'
for tick in range(150):
    status = json.loads((PRIOR / 'latest-status.json').read_text())
    gpu = status['jobs'].get('gpu', {})
    assert gpu['job_id'] == 'j-1794568802-960669'
    controller = (PRIOR / 'control-combined.log').read_text()
    if (gpu.get('phase') in TERMINAL and len(gpu.get('replicas', [])) == 1
            and gpu['replicas'][0]['Phase'] in TERMINAL and '"terminal": true' in controller):
        assert gpu['phase'] == gpu['replicas'][0]['Phase'] == 'Succeeded', \
            'Prior experiment failed; inspect its contracts before a further launch'
        assert 'e55816f5-d63a-432a-92d6-936c0f262609' in controller
        (HERE / 'prior-release.json').write_text(json.dumps(status, indent=2) + '\n')
        print('PRIOR_GPU_RELEASE_VERIFIED', gpu['job_id'], flush=True)
        break
    time.sleep(20)
else:
    raise TimeoutError('Prior GPU was not terminal and reconciled within the bounded wait')
result = subprocess.run(['python3', str(HERE / 'submit.py')])
raise SystemExit(result.returncode)
