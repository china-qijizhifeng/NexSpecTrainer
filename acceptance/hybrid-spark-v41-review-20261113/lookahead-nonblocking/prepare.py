"""Freeze nonblocking lookahead without changing the user's HEAD or index."""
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
PRIOR = HERE.parent / 'tier-fused-perf-r1'
PARENT = '7327b3ebde1d7b384889061538fd5d497b53c4a8'
REF = 'refs/codex/hybrid-lookahead-nonblocking-20261114-r1'
ROOT = '/mnt/work/shom/hybrid-spark-native-v41-lookahead-nonblocking-20261114-r1'
assert not (HERE / 'preparation.json').exists()
released = json.loads((PRIOR / 'resource-receipts.json').read_text())
assert released['all_terminal'] and released['measurement_state'] == 'completed'
inputs = json.loads((PRIOR / 'controller-inputs.json').read_text())


def git(*argv, env=None, input=None):
    return subprocess.check_output(['git', '-C', str(REPO), *argv], env=env, input=input).decode().strip()


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2)+'\n')


paths = [str(path.relative_to(REPO)) for path in sorted(HERE.glob('*.py'))]
paths += ['specforge/hybrid/config.py', 'specforge/hybrid/sglang_runtime.py',
    'specforge/hybrid/lookahead.py', 'tests/test_runtime/test_hybrid_runtime.py',
    'patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch',
    'patches/sglang/v41-hybrid-spark-38d9e4a3fe/manifest.json']
with tempfile.TemporaryDirectory(prefix='hybrid-lookahead-index-') as temporary:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary)/'index'))
    git('read-tree', PARENT, env=env)
    git('add', '--', *paths, env=env)
    tree = git('write-tree', env=env)
    commit = git('commit-tree', tree, '-p', PARENT,
        input=b'Validate TP-consistent nonblocking lookahead graph hints on DeNovoSWE\n')
git('update-ref', REF, commit)
git('bundle', 'create', str(HERE / 'source.bundle'), REF, '^'+PARENT)
raw = (HERE / 'source.bundle').read_bytes()
run = '/mnt/work/shom/training_runs/hybrid-v41-lookahead-' + commit[:7] + '-r1'
source = ROOT + '/source'
old_root = inputs['control_root']
old_run = inputs['run_dir']
inputs.update(control_root=ROOT, run_dir=run, prior_run=released['run_dir'],
    prior_uuid=released['managed_uuid'], prior_terminal_phase='Succeeded',
    source_base=old_root+'/source', source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(raw).decode(), source_bundle_sha256=hashlib.sha256(raw).hexdigest())
inputs['gpu_payload']['Name'] = 'hybrid-v41-lookahead-r1'
task = inputs['gpu_payload']['TaskSpecs']['t0']
task['MaxRunningDuration'] = '2h'
task['Env']['PYTHONPATH'] = inputs['preflight_environment']['PYTHONPATH'] = ':'.join([
    source, '/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages', '/opt/nexspec/overlay', '/opt/nexspec/tile'])
old_command = inputs['gpu_command'][2]
namespace = {}
exec(old_command[:old_command.index('\nimport json,os,runpy,subprocess')], namespace)
argv = [value.replace(old_root+'/source', source).replace(old_run, run).replace(
    'tier-optimization/run_tiers.py', 'lookahead-nonblocking/run_benchmark.py')
    for value in namespace['parameters']['argv']]
baseline = argv.index('--runtime-baseline')
del argv[baseline:baseline+2]
argv[argv.index('--passes')+1] = '4'
body = old_command[old_command.index('\nimport json,os,runpy,subprocess'):].replace('repeats=1', 'repeats=2')
body = body.replace('native-av-tier-throughput', 'native-nonblocking-lookahead-throughput')
inputs['gpu_command'] = ['python3', '-c', 'parameters='+repr(dict(argv=argv, source_commit=commit,
    server_order=['old-1', 'new-1', 'new-2', 'old-2']))+body]
write('controller-inputs.json', inputs)
controller = (PRIOR / 'controller.py').read_text().replace('hybrid-v41-av-fused-perf', 'hybrid-v41-lookahead')
anchor = '    cli = str(skill / "scripts/training_run.py")'
preflight = '''    for command in (['--help'], ['train', '--help'], ['eval', '--help']):
        call(['python3', '-m', 'specforge.nsp.cli', *command], 'nsp-'+'-'.join(command).replace('-', ''), call_env=work_env)
    patch_check = "import runpy;from pathlib import Path;m=runpy.run_path(" + repr(str(source / 'acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/run_benchmark.py')) + ");p=Path(" + repr(str(control / 'native-preflight')) + ");p.mkdir();m['private_runtime'](p)"
    call(['python3', '-c', patch_check], 'native-patch-preflight', call_env=work_env)
'''
assert controller.count(anchor) == 1
controller = controller.replace(anchor, preflight+anchor)
(HERE/'controller.py').write_text(controller)
for name in ('observer.py', 'monitor.py', 'submit.py', 'finalize.py'):
    (HERE/name).write_text((PRIOR/name).read_text())
for kind in ('control', 'observer'):
    payload = json.loads((PRIOR/(kind+'-payload.json')).read_text())
    payload['Name'] = 'hybrid-v41-lookahead-r1-'+kind
    task = payload['TaskSpecs']['t0']
    task['MaxRunningDuration'] = '3h'
    task['Command'] = (['python3', '-c', controller,
        base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()] if kind == 'control' else
        ['python3', '-c', (HERE/'observer.py').read_text(), run, ROOT])
    write(kind+'-payload.json', payload)
write('preparation.json', dict(source_commit=commit, parent=PARENT, source_ref=REF, run_dir=run,
    bundle_sha256=hashlib.sha256(raw).hexdigest(), control_root=ROOT, gpu_count=8, repeats=2,
    measured_requests=484, workload_kind='training', skill_commit=inputs['skill_commit'],
    comparison='synchronous exact cap rightsizing versus nonblocking lookahead; identical AV policy',
    numerical_equivalence_tested=False,
    frozen_files={name:hashlib.sha256((REPO/name).read_bytes()).hexdigest() for name in paths}))
print('LOOKAHEAD_PREPARED', commit, run, 'bundle_bytes='+str(len(raw)))
