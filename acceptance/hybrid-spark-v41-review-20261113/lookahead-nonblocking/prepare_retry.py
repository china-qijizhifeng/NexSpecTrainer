"""Prepare a fresh matched run after accepting the released-slot regression fix."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE.parent / 'lookahead-nonblocking-r2'
OUT.mkdir(exist_ok=False)
prior = json.loads((HERE/'resource-receipts.json').read_text())
assert prior['all_terminal'] and prior['measurement_state'] == 'failed-during-new-warmup'
PARENT = prior['source_commit']
REF = 'refs/codex/hybrid-lookahead-nonblocking-20261114-r2'
ROOT = '/mnt/work/shom/hybrid-spark-native-v41-lookahead-nonblocking-20261114-r2'
inputs = json.loads((HERE/'controller-inputs.json').read_text())


def git(*argv, env=None, input=None):
    return subprocess.check_output(['git', '-C', str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


paths = ['specforge/hybrid/sglang_runtime.py', 'tests/test_runtime/test_hybrid_runtime.py']
paths += [str((HERE/name).relative_to(REPO)) for name in ('gpu_gate.py', 'run_benchmark.py', 'prepare_retry.py', 'finalize.py')]
with tempfile.TemporaryDirectory(prefix='hybrid-lookahead-retry-index-') as tmp:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp)/'index'))
    git('read-tree', PARENT, env=env)
    git('add', '--', *paths, env=env)
    commit = git('commit-tree', git('write-tree', env=env), '-p', PARENT,
        input=b'Reject released lookahead slots before generation lookup; rerun matched throughput\n')
git('update-ref', REF, commit)
git('bundle', 'create', str(OUT/'source.bundle'), REF, '^'+PARENT)
raw = (OUT/'source.bundle').read_bytes()
source = ROOT+'/source'
run = '/mnt/work/shom/training_runs/hybrid-v41-lookahead-'+commit[:7]+'-r2'
old_root,old_run = inputs['control_root'], inputs['run_dir']
inputs.update(control_root=ROOT, run_dir=run, prior_run=prior['run_dir'], prior_uuid=prior['managed_uuid'],
    prior_terminal_phase='Failed', source_base=old_root+'/source', source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(raw).decode(), source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs['gpu_payload']['Name'] = 'hybrid-v41-lookahead-r2'
inputs['gpu_payload']['TaskSpecs']['t0']['Env']['PYTHONPATH'] = inputs['preflight_environment']['PYTHONPATH'] = ':'.join([
    source, '/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages', '/opt/nexspec/overlay', '/opt/nexspec/tile'])
old_command = inputs['gpu_command'][2]
namespace = {}
exec(old_command[:old_command.index('\nimport json,os,runpy,subprocess')], namespace)
argv = [value.replace(old_root+'/source', source).replace(old_run, run) for value in namespace['parameters']['argv']]
body = old_command[old_command.index('\nimport json,os,runpy,subprocess'):]
inputs['gpu_command'] = ['python3', '-c', 'parameters='+repr(dict(argv=argv, source_commit=commit,
    server_order=['new-1', 'old-1', 'old-2', 'new-2']))+body]
controller = (HERE/'controller.py').read_text()
anchor = '          "--label", "hybrid-v41-lookahead"], "prepare")'
assert controller.count(anchor)==1
controller = controller.replace(anchor, '          "--label", "hybrid-v41-lookahead", "--retry-of", inputs["prior_uuid"]], "prepare")')
for name in ('controller.py', 'observer.py', 'monitor.py', 'submit.py', 'finalize.py'):
    (OUT/name).write_text(controller if name=='controller.py' else (HERE/name).read_text())
for kind in ('control', 'observer'):
    payload = json.loads((HERE/(kind+'-payload.json')).read_text())
    payload['Name'] = 'hybrid-v41-lookahead-r2-'+kind
    payload['TaskSpecs']['t0']['Command'] = (['python3', '-c', controller,
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(),9)).decode()] if kind=='control' else
        ['python3', '-c', (OUT/'observer.py').read_text(), run, ROOT])
    write(kind+'-payload.json', payload)
write('controller-inputs.json', inputs)
write('preparation.json', dict(source_commit=commit, parent=PARENT, source_ref=REF,
    run_dir=run, control_root=ROOT, bundle_sha256=hashlib.sha256(raw).hexdigest(),
    gpu_count=8, repeats=2, measured_requests=484, workload_kind='training',
    skill_commit=inputs['skill_commit'], retry_of=prior['managed_uuid'],
    comparison='synchronous exact cap rightsizing versus nonblocking lookahead; new/old/old/new',
    numerical_equivalence_tested=False,
    frozen_files={name:hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in paths}))
print('LOOKAHEAD_RETRY_PREPARED', commit, run)
