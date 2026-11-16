"""Freeze AV inputs without altering the user's branch or index."""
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
BASE = HERE.parent / 'acceptance-r1'
PARENT = '6e222c2d1a44d7bc591a24907c551753b763f28d'
REF = 'refs/codex/hybrid-review-av-cost-20261113-r2'
CONTROL = '/mnt/work/shom/hybrid-spark-native-v41-review-av-cost-20261113-r2'
SOURCE = CONTROL + '/source'
CALIBRATOR = 'acceptance/hybrid-spark-v41-review-20261113/calibration/source-dedup/ngram-calibrator.json'
CLI = '/Users/shom/yicloud-skill/scripts/yicloud_api.py'
CREDENTIALS = '/Users/shom/Documents/base-remote-mac/yicloud-access-key.md'


def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + '\n')


def git(*argv, env=None, input=None):
    return subprocess.check_output(['git', '-C', str(REPO), *argv], env=env, input=input).decode().strip()


assert not (HERE / 'preparation.json').exists(), 'Do not replace frozen experiment inputs'
paths = [
    'specforge/nsp/eval_config.py', 'specforge/nsp/serving_eval.py',
    'tests/test_nsp/test_serving_cli.py', 'docs/nsp.md', CALIBRATOR,
    *[str(path.relative_to(REPO)) for path in sorted((HERE.parent / 'av-cost').glob('*.py'))],
    'acceptance/hybrid-spark-v41-review-20261113/av-cost/README.md',
]
assert hashlib.sha256((REPO / CALIBRATOR).read_bytes()).hexdigest() == \
    'f30e1653f277913c1cbecdbfff892551d13523a6bd3d705ada636c969fb799c4'
runtime = sorted((REPO / 'specforge/hybrid').glob('*.py')) + [
    REPO / 'patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch',
    REPO / 'patches/sglang/v41-hybrid-spark-38d9e4a3fe/manifest.json']
for path in runtime:
    prior = subprocess.check_output(['git', '-C', str(REPO), 'show', PARENT + ':' + str(path.relative_to(REPO))])
    assert prior == path.read_bytes(), 'Runtime changed since the acceptance snapshot: ' + str(path)

with tempfile.TemporaryDirectory(prefix='hybrid-av-index-') as directory:
    env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / 'index'))
    git('read-tree', PARENT, env=env)
    git('add', '--', *paths, env=env)
    tree = git('write-tree', env=env)
    commit = git('commit-tree', tree, '-p', PARENT, input=b'Collect batch-one native Hybrid AV costs through nsp\n')
git('update-ref', REF, commit)
git('bundle', 'create', str(HERE / 'source.bundle'), REF, '^' + PARENT)
bundle = (HERE / 'source.bundle').read_bytes()
run = '/mnt/work/shom/training_runs/hybrid-v41-review-av-' + commit[:7] + '-r2'
inputs = json.loads((BASE / 'controller-inputs.json').read_text())
inputs.update(control_root=CONTROL, run_dir=run,
    prior_run='/mnt/work/shom/training_runs/hybrid-v41-review-av-6e222c2-r1',
    prior_uuid='f27ae9fe-042f-4410-b46c-2e1c2f322557', prior_terminal_phase='Failed',
    source_base='/mnt/work/shom/hybrid-spark-native-v41-review-av-cost-20261113-r1/source',
    source_commit=commit, source_ref=REF,
    source_bundle=base64.b64encode(bundle).decode(),
    source_bundle_sha256=hashlib.sha256(bundle).hexdigest())
gpu = inputs['gpu_payload']
gpu['Name'] = 'hybrid-v41-review-av-cost-r2'
gpu['TaskSpecs']['t0']['Env']['PYTHONPATH'] = inputs['preflight_environment']['PYTHONPATH'] = \
    ':'.join([SOURCE, '/opt/nexspec/overlay/nvidia_cutlass_dsl/dsl_packages',
              '/opt/nexspec/overlay', '/opt/nexspec/tile'])
argv = ['python3', SOURCE + '/acceptance/hybrid-spark-v41-review-20261113/av-cost/run_cost.py',
    '--prompts', '/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/measured-prompts.jsonl',
    '--prompt-manifest', '/mnt/work/shom/hybrid-spark-native-v41-20261113-denovo-ctx8k-r1/control/frozen-inputs/inputs.json',
    '--calibrator', SOURCE + '/' + CALIBRATOR,
    '--model', '/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017',
    '--output-dir', run + '/full-model', '--repeats', '3', '--output-tokens', '128']
wrapper = "parameters=" + repr(dict(argv=argv, source_commit=commit)) + '''
import json,os,runpy,subprocess
from pathlib import Path
workspace=Path(os.environ['WORKSPACE'])
cache=runpy.run_path(str(workspace/'scripts/with_kernel_cache.py'))
settings,directories=cache['cache_environment'](Path('/mnt/work/shom/training_runs/hybrid-v41-full-0fdd86e-r2/cache'),'sglang-03a08910-sm90',dict(os.environ))
for path in set(directories.values()):
 if path:Path(path).mkdir(parents=True,exist_ok=True)
os.environ.update(settings)
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,driver_version','--format=csv,noheader'],text=True).splitlines()
Path(os.environ['RUN_DIR'],'gpu-inventory.json').write_text(json.dumps(rows,indent=2))
assert len(rows)==8 and all('H200' in row for row in rows)
Path(os.environ['RUN_DIR'],'config.yaml').write_text(json.dumps(dict(kind='native-hybrid-bs1-av-sps-cost',source_commit=parameters['source_commit'],argv=parameters['argv'],tensor_parallel=8,expert_parallel=8,concurrency=1,requested_m=list(range(1,17)),context_bin_width=8192,repeats=3,simulation='AL=1 for cost collection only',actual_av_simulation=False,cost_output_tokens=128,actual_av_max_output_tokens=512,numerical_equivalence_tested=False,kernel_cache=settings),indent=2))
os.execvp(parameters['argv'][0],parameters['argv'])
'''
compile(wrapper, '<av-wrapper>', 'exec')
inputs['gpu_command'] = ['python3', '-c', wrapper]
write('controller-inputs.json', inputs)
controller = (BASE / 'controller.py').read_text().replace('"hybrid-v41-review-perf"', '"hybrid-v41-review-av-cost"')
controller = controller.replace('--label", "hybrid-v41-review-av-cost"]', '--label", "hybrid-v41-review-av-cost", "--retry-of", "f27ae9fe-042f-4410-b46c-2e1c2f322557"]')
(HERE / 'controller.py').write_text(controller)
observer = (HERE.parent / 'av-r1/observer.py').read_text()
observer_needle = '    for path in sorted(run.glob("**/server.log")):'
observer_extra = '    for path in sorted(run.glob("logs/replica-*.log")):\n        offset = positions.get(str(path), 0)\n        size = path.stat().st_size\n        if size <= offset:\n            continue\n        with path.open("rb") as source:\n            source.seek(offset)\n            raw = source.read().decode(errors="replace")\n        positions[str(path)] = size\n        print("RUNTIME_PROGRESS", str(path), raw[-16000:], flush=True)\n'
assert observer.count(observer_needle) == 1
observer = observer.replace(observer_needle, observer_extra + observer_needle)

(HERE / 'observer.py').write_text(observer)
monitor = (HERE.parent / 'av-r1/monitor.py').read_text().replace('"COST_PROGRESS",', '"COST_PROGRESS", "RUNTIME_PROGRESS",')
(HERE / 'monitor.py').write_text(monitor)

payloads = {}
for kind in ('control', 'observer'):
    payload = json.loads((BASE / f'{kind}-payload.json').read_text())
    payload['Name'] = 'hybrid-v41-review-av-cost-r2-' + kind
    if kind == 'control':
        command = ['python3', '-c', controller, base64.b64encode(zlib.compress(json.dumps(inputs).encode(), 9)).decode()]
    else:
        command = ['python3', '-c', observer, run, CONTROL]
    payload['TaskSpecs']['t0']['Command'] = command
    write(kind + '-payload.json', payload)
    payloads[kind] = payload

env = {key: value for key, value in os.environ.items()
       if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
for kind in ('observer', 'control'):
    result = subprocess.run(['python3', CLI, 'job', 'v1alpha1', 'CreateJob', '--method', 'POST',
        '--body-file', str(HERE / f'{kind}-payload.json'), '--credentials-file', CREDENTIALS,
        '--non-training-reason',
        'CPU-only transport, managed submission/reconciliation and shared-file observation; executes no model or benchmark'],
        env=env, capture_output=True, text=True, timeout=50)
    (HERE / f'{kind}-reviewed-plan.json').write_text(result.stdout)
    (HERE / f'{kind}-reviewed-plan.stderr').write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan['body'] == payloads[kind] and plan['method'] == 'POST'
    print('REVIEWED_CPU_PLAN', kind, plan['method'], plan['url'], payloads[kind]['Name'])
write('preparation.json', dict(source_commit=commit, parent=PARENT, tree=tree, source_ref=REF,
    bundle_bytes=len(bundle), bundle_sha256=hashlib.sha256(bundle).hexdigest(),
    control_root=CONTROL, run_dir=run, runtime_identical_to_acceptance_r1=True,
    calibrator_sha256=hashlib.sha256((REPO / CALIBRATOR).read_bytes()).hexdigest(),
    skill_commit=inputs['skill_commit'], cost_requests=432, actual_av_requests=9,
    gpu_count=8, new_nsp_capability='native ignore_eos, default false',
    frozen_files={path: hashlib.sha256((REPO / path).read_bytes()).hexdigest() for path in paths},
    retry_of='f27ae9fe-042f-4410-b46c-2e1c2f322557', numerical_equivalence_tested=False))
print('AV_PREPARED', commit, run, 'bundle_bytes=' + str(len(bundle)))
