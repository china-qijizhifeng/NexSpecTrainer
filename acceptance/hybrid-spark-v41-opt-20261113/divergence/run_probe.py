"""Repeat the two shortest divergent prefixes with native nsp evaluations.

Two servers run sequentially on one allocation. Target-only and original Hybrid
each run eight unobserved and four observed copies of each prompt. This is a
correctness diagnosis; synchronizing observations must not be timed as serving.
"""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import requests

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / 'hybrid-spark-v41-20261112'
sys.path.insert(0, str(PRIOR))
from full_model_acceptance import nsp_run, stop, write
import long_context_acceptance as context
from native_cycle_hook import install as install_cycles, DIRECTORY_ENV
from probe_hook import instrument, CONTROL_ENV


def comparison(rows):
    groups = {}
    for row in rows:
        key = row['sample_id'].split('-repeat-')[0]
        groups.setdefault(key, []).append(row)
    result = {}
    for key, copies in groups.items():
        differences = []
        for a, b in itertools.combinations(copies, 2):
            aa, bb = a['output_ids'], b['output_ids']
            pos = next((i for i, (x, y) in enumerate(zip(aa, bb)) if x != y), min(len(aa), len(bb)))
            if pos != len(aa) or pos != len(bb):
                differences.append(dict(first=a['sample_id'], second=b['sample_id'], position=pos,
                    first_token=aa[pos] if pos < len(aa) else None,
                    second_token=bb[pos] if pos < len(bb) else None))
        result[key] = dict(copies=len(copies), differing_pairs=len(differences), differences=differences,
                          unique_outputs=len({tuple(r['output_ids']) for r in copies}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--calibrator', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original = list(map(json.loads, args.prompts.read_text().splitlines()))
    selected = [next(r for r in original if len(r['input_ids']) == n) for n in [6705, 13018]]
    write(output / 'inputs.json', dict(samples=[dict(id=r['id'], tokens=len(r['input_ids'])) for r in selected],
        baseline_commit=subprocess.check_output(['git', '-C', str(args.baseline_source), 'rev-parse', 'HEAD'], text=True).strip(),
        max_new_tokens=64, unobserved_repeats=8, observed_repeats=4))
    assert json.loads((output / 'inputs.json').read_text())['baseline_commit'] == '0ec794c0a506db753015a5eb2573232c59da463d'
    if args.preflight_only:
        print('CPU_PREFLIGHT_PASSED', flush=True)
        return
    context.MAX_NEW_TOKENS = 64
    native = Path(importlib.util.find_spec('sglang').origin).parent
    private = output / 'runtime'
    shutil.copytree(native, private / 'python/sglang', symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Use original adapter and original native patch, excluding all optimizations.
    from specforge.hybrid.runtime_patch import apply_bundle
    write(output / 'patch.json', apply_bundle(private,
        args.baseline_source / 'patches/sglang/v41-hybrid-spark-38d9e4a3fe', execute=True))
    instrument(private / 'python/sglang', output / 'instrumentation.json')
    install_cycles(private / 'python/sglang', output / 'cycle-instrumentation.json')
    results = {}
    try:
        for variant in ['target', 'hybrid']:
            folder = output / variant
            folder.mkdir()
            control = folder / 'probe-control.json'
            write(control, dict(enabled=False, phase='startup', output=str(folder / 'snapshots')))
            env = dict(os.environ)
            for key in [DIRECTORY_ENV, 'SGLANG_DSPARK_HYBRID_CONFIG', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK']:
                env.pop(key, None)
            env.update(SGLANG_RAGGED_VERIFY_MODE='static', SGLANG_DSPARK_USE_GREEDY_DRAFT='1',
                       SGLANG_JIT_DEEPGEMM_FAST_WARMUP='1')
            env[CONTROL_ENV] = str(control)
            env['PYTHONPATH'] = os.pathsep.join([str(private / 'python'), str(HERE), str(PRIOR),
                str(args.baseline_source), env.get('PYTHONPATH', '')])
            if variant == 'hybrid':
                config = folder / 'hybrid-config.json'
                write(config, dict(mode='hybrid', calibrator=str(args.calibrator), extra_budget_per_request=15, slot_price=0.0))
                env['SGLANG_DSPARK_HYBRID_CONFIG'] = str(config)
                (folder / 'verify-cycles').mkdir()
                env[DIRECTORY_ENV] = str(folder / 'verify-cycles')
            argv = context.server_command(args.model, variant, 30000)
            write(folder / 'launch.json', dict(command=argv, environment={k:v for k,v in env.items()
                if k.startswith(('SGLANG_', 'HYBRID_', 'PYTHONPATH'))}))
            try:
                requests.get('http://127.0.0.1:30000/get_server_info', timeout=2)
            except requests.RequestException:
                pass
            else:
                raise RuntimeError('dedicated port occupied')
            log = (folder / 'server.log').open('x')
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                started = time.monotonic()
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'{variant} server exited {process.returncode}')
                    if time.monotonic() - started > 1800:
                        raise TimeoutError('server readiness')
                    try:
                        info = requests.get('http://127.0.0.1:30000/get_server_info', timeout=3)
                        if info.ok:
                            write(folder / 'server-info.json', info.json())
                            print('SERVER_READY', variant, flush=True)
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                for phase, repeats in [('unobserved', 8), ('observed', 4)]:
                    phase_folder = folder / phase
                    phase_folder.mkdir()
                    # Interleave copies of the two prefixes to exercise request-slot reuse.
                    inputs = [dict(r, id=r['id'] + f'-repeat-{i:02d}') for i in range(repeats) for r in selected]
                    prompts = phase_folder / 'prompts.jsonl'
                    prompts.write_text(''.join(json.dumps(r) + '\n' for r in inputs))
                    temporary = control.with_suffix('.tmp')
                    write(temporary, dict(enabled=phase=='observed', phase=phase, output=str(folder / 'snapshots')))
                    os.replace(temporary, control)
                    config = dict(metrics=['performance'] if variant=='target' else ['al', 'performance'], seed=42,
                        serving=dict(protocol='native', url='http://127.0.0.1:30000', model='deepseek-v4.1-flash',
                            checkpoint_field='model_path', prompts=str(prompts), max_new_tokens=64,
                            timeout=600, concurrency=1, warmup_requests=1,
                            expected_server_args=dict(model_path=str(args.model), random_seed=42,
                                speculative_algorithm=None if variant=='target' else 'DSPARK')))
                    config_path = phase_folder / 'eval.json'
                    write(config_path, config)
                    base = [sys.executable, '-m', 'specforge.nsp.cli', '--root', str(folder / 'nsp')]
                    status, result, attempt = nsp_run(base, ['eval', str(args.model), '-c', str(config_path),
                        '--name', variant + '-' + phase, '--request-id', variant + '-' + phase], phase_folder, 'measured')
                    rows = [json.loads(line) for line in (attempt / 'requests.jsonl').read_text().splitlines()]
                    results[variant + '_' + phase] = dict(run_id=status['id'], repeated_outputs=comparison(rows))
                    write(phase_folder / 'repeatability.json', results[variant + '_' + phase])
                    print('REPEATABILITY_RESULT', json.dumps(results[variant + '_' + phase]), flush=True)
            finally:
                stop(process, log)
    finally:
        write(output / 'summary.json', dict(results=results, scope='diagnosis only; observed phases synchronize CUDA'))


if __name__ == '__main__':
    main()
