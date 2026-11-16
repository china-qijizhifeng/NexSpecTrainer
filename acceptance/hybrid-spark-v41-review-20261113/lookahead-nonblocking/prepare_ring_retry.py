"""Freeze the ring/cache fix and a bounded full-model diagnostic probe."""
import base64
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--iteration', type=int, default=3)
parser.add_argument('--diagnostic-decisions', action='store_true')
parser.add_argument('--diagnostic-requests', type=int, default=2)
args = parser.parse_args()
iteration = args.iteration
assert iteration >= 3
PRIOR = HERE.parent / f'lookahead-nonblocking-r{iteration-1}'
OUT = HERE.parent / f'lookahead-nonblocking-r{iteration}'
OUT.mkdir(exist_ok=False)
prior = json.loads((PRIOR / 'resource-receipts.json').read_text())
assert prior['all_terminal']
PARENT = prior['source_commit']
REF = f'refs/codex/hybrid-lookahead-nonblocking-20261114-r{iteration}'
ROOT = f'/mnt/work/shom/hybrid-spark-native-v41-lookahead-nonblocking-20261114-r{iteration}'
inputs = json.loads((PRIOR / 'controller-inputs.json').read_text())
# A transport/preflight failure may leave a frozen source checkout without
# creating a managed GPU run. Keep that source as the next bundle's base, but
# bind lifecycle checks and retry_of to the last actual managed experiment.
managed_uuid = prior.get('managed_uuid') or inputs['prior_uuid']
managed_run = prior['run_dir'] if prior.get('managed_uuid') else inputs['prior_run']
managed_phase = prior['jobs']['gpu']['phase'] if prior.get('managed_uuid') else inputs['prior_terminal_phase']


def git(*argv, env=None, input=None):
    return subprocess.check_output(['git', '-C', str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


paths = ['specforge/hybrid/sglang_runtime.py', 'specforge/hybrid/lookahead.py',
    'tests/test_runtime/test_hybrid_runtime.py',
    'patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch',
    'patches/sglang/v41-hybrid-spark-38d9e4a3fe/manifest.json']
paths += [str((HERE / name).relative_to(REPO)) for name in
    ('gpu_gate.py', 'run_benchmark.py', 'probe_trace.py', 'decision_trace.py', 'prepare_ring_retry.py')]
paths.append(str((HERE.parent / 'calibrated-throughput/analyze_benchmark.py').relative_to(REPO)))
with tempfile.TemporaryDirectory(prefix='hybrid-lookahead-ring-index-') as tmp:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
    git('read-tree', PARENT, env=env)
    git('add', '--', *paths, env=env)
    commit = git('commit-tree', git('write-tree', env=env), '-p', PARENT,
        input=b'Keep GPU lookahead cache when the optional host-copy ring is busy; add long probe\n')
git('update-ref', REF, commit)
git('bundle', 'create', str(OUT / 'source.bundle'), REF, '^' + PARENT)
raw = (OUT / 'source.bundle').read_bytes()
source = ROOT + '/source'
run = '/mnt/work/shom/training_runs/hybrid-v41-lookahead-' + commit[:7] + f'-r{iteration}'
old_root, old_run = inputs['control_root'], inputs['run_dir']
inputs.update(control_root=ROOT, run_dir=run, prior_run=managed_run, prior_uuid=managed_uuid,
    prior_terminal_phase=managed_phase, source_base=old_root + '/source', source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(raw).decode(), source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs['gpu_payload']['Name'] = f'hybrid-v41-lookahead-r{iteration}'
inputs['gpu_payload']['TaskSpecs']['t0']['Env']['PYTHONPATH'] = inputs['preflight_environment']['PYTHONPATH'] = ':'.join([
    source, '/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages', '/opt/nexspec/overlay', '/opt/nexspec/tile'])
inputs['gpu_command'] = [value.replace(old_root + '/source', source).replace(old_run, run).replace(PARENT, commit)
    if isinstance(value, str) else value for value in inputs['gpu_command']]
command = inputs['gpu_command'][2]
split = command.index('\nimport json,os,runpy,subprocess')
namespace = {}
exec(command[:split], namespace)
parameters = namespace['parameters']
if args.diagnostic_decisions:
    argv = parameters['argv']
    if '--diagnostic-decisions' not in argv:
        argv.append('--diagnostic-decisions')
    if '--diagnostic-requests' in argv:
        argv[argv.index('--diagnostic-requests')+1] = str(args.diagnostic_requests)
    else:
        argv.extend(['--diagnostic-requests', str(args.diagnostic_requests)])
    parameters['server_order'] = ['new-1']
else:
    argv = parameters['argv']
    if '--diagnostic-decisions' in argv:
        argv.remove('--diagnostic-decisions')
    if '--diagnostic-requests' in argv:
        index = argv.index('--diagnostic-requests')
        del argv[index:index+2]
    parameters['server_order'] = ['new-1', 'old-1', 'old-2', 'new-2']
inputs['gpu_command'][2] = 'parameters=' + repr(parameters) + command[split:]
for name in ('controller.py', 'observer.py', 'monitor.py', 'submit.py', 'finalize.py'):
    (OUT / name).write_text(((HERE if name == 'finalize.py' else PRIOR) / name).read_text())
observer = (OUT / 'observer.py').read_text()
anchor = '    for path in sorted(run.glob("**/cells.jsonl")):'
assert observer.count(anchor) == 1
if 'for pattern in ("**/probe-trace-rank-*.jsonl"' not in observer:
    observer = observer.replace(anchor, '''    for pattern in ("**/probe-trace-rank-*.jsonl", "**/attempts/*/worker.log"):
        for path in sorted(run.glob(pattern)):
            offset = positions.get(str(path), 0)
            size = path.stat().st_size
            if size <= offset:
                continue
            with path.open('rb') as source:
                source.seek(offset)
                raw = source.read().decode(errors='replace')
            positions[str(path)] = size
            print('PROBE_TRACE', str(path), raw[-16000:], flush=True)
''' + anchor)
observer = observer.replace('"**/probe-trace-rank-*.jsonl",',
    '"**/probe-trace-rank-*.jsonl", "**/decision-trace-rank-*.json",')
(OUT / 'observer.py').write_text(observer)
for kind in ('control', 'observer'):
    payload = json.loads((PRIOR / (kind + '-payload.json')).read_text())
    payload['Name'] = f'hybrid-v41-lookahead-r{iteration}-' + kind
    payload['TaskSpecs']['t0']['Command'] = (['python3', '-c', (OUT / 'controller.py').read_text(),
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()] if kind == 'control' else
        ['python3', '-c', observer, run, ROOT])
    write(kind + '-payload.json', payload)
write('controller-inputs.json', inputs)
write('preparation.json', dict(source_commit=commit, parent=PARENT, source_ref=REF,
    run_dir=run, control_root=ROOT, bundle_sha256=hashlib.sha256(raw).hexdigest(),
    gpu_count=8, repeats=0 if args.diagnostic_decisions else 2,
    measured_requests=args.diagnostic_requests if args.diagnostic_decisions else 484, workload_kind='training',
    skill_commit=inputs['skill_commit'], retry_of=managed_uuid,
    comparison='synchronous exact cap rightsizing versus nonblocking lookahead; new/old/old/new',
    hypothesis='one source confidence snapshot prevents rank-local native AV budget/tier divergence',
    probe='one 512-token request before each measurement; new rank traces restored before measurement',
    diagnostic_decisions=args.diagnostic_decisions,
    numerical_equivalence_tested=False,
    frozen_files={name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in paths}))
print('LOOKAHEAD_RING_RETRY_PREPARED', commit, run)
