"""Measure native accepted drafts on all frozen DeNovoSWE prefixes through nsp.

This records acceptance, not a numerical differential. Debug request records
are enabled for source/cap attribution, so timing is diagnostic only.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import requests

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
PRIOR = HERE.parent / 'hybrid-spark-v41-20261112'
sys.path.insert(0, str(PRIOR))
import long_context_acceptance as context
from full_model_acceptance import nsp_run, sha, stop, write
from native_cycle_hook import DIRECTORY_ENV, install, load_cycles
from specforge.hybrid.runtime_patch import apply_bundle


def private_runtime(output, variant, installed):
    private = output / ('runtime-' + variant)
    shutil.copytree(installed, private / 'python/sglang', symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(SOURCE / 'specforge', private / 'trainer/specforge',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    bundle = SOURCE / 'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
    write(output / ('patch-' + variant + '.json'), apply_bundle(private, bundle, execute=True))
    install(private / 'python/sglang', output / ('cycles-' + variant + '.json'))
    return private


def evaluate(args, folder, label, rows, *, temperature=0.0, max_new_tokens=512):
    phase = folder / label
    phase.mkdir()
    prompts = phase / 'prompts.jsonl'
    prompts.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    spec = dict(metrics=['al', 'performance'], seed=42,
        serving=dict(protocol='native', url='http://127.0.0.1:30000', model='deepseek-v4.1-flash',
            checkpoint_field='model_path', prompts=str(prompts), temperature=temperature,
            max_new_tokens=max_new_tokens, timeout=2400, concurrency=1, warmup_requests=0,
            expected_server_args=dict(model_path=str(args.model), random_seed=42,
                                      speculative_algorithm='DSPARK')))
    config = phase / 'eval.json'
    write(config, spec)
    base = [sys.executable, '-m', 'specforge.nsp.cli', '--root', str(folder / 'nsp')]
    status, result, attempt = nsp_run(base,
        ['eval', str(args.model), '-c', str(config), '--name', folder.name + '-' + label,
         '--request-id', folder.name + '-' + label], phase, 'eval')
    receipts = [json.loads(line) for line in (attempt / 'requests.jsonl').read_text().splitlines()]
    assert len(receipts) == len(rows)
    observed = [load_cycles(folder / 'verify-cycles', row, 15 if folder.name == 'hybrid' else 5)
                for row in receipts]
    write(phase / 'native-cycles.json', observed)
    write(phase / 'result.json', dict(run_id=status['id'], result=result, requests=receipts))
    print('ACCEPTANCE_REQUESTS_COMPLETE', folder.name, label,
          json.dumps(dict(requests=len(receipts), output_tokens=sum(r['completion_tokens'] for r in receipts),
                          verify_cycles=sum(len(r['cycles']) for r in observed))), flush=True)
    return dict(run_id=status['id'], requests=len(receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prompts', 'prompt-manifest', 'calibrator', 'model', 'output-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = context.load_frozen_prompts(args.model, args.prompts, args.prompt_manifest, output)
    assert len(rows) == 121
    calibrator = context.freeze_calibrator(args.model, args.calibrator, output)
    write(output / 'experiment.json', dict(source_commit=subprocess.check_output(
        ['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        prompt_sha256=sha(args.prompts), requests_per_variant=len(rows), max_new_tokens=512,
        seed=42, concurrency=1, server_order=['dspark', 'hybrid'],
        observability='core,reqs; per-request source, length, verify cap and survival',
        numerical_equivalence_tested=False, timing_scope='diagnostic: request observability adds D2H'))
    installed = Path(importlib.util.find_spec('sglang').origin).parent
    runtimes = {variant: private_runtime(output, variant, installed) for variant in ('dspark', 'hybrid')}
    for command in (['--help'], ['train', '--help'], ['eval', '--help']):
        subprocess.run([sys.executable, '-m', 'specforge.nsp.cli', *command],
                       check=True, stdout=subprocess.DEVNULL)
    if args.preflight_only:
        print('CPU_PREFLIGHT_PASSED', json.dumps(dict(requests=len(rows), variants=list(runtimes))), flush=True)
        return
    results = {}
    try:
        for variant, private in runtimes.items():
            folder = output / variant
            folder.mkdir()
            env = dict(os.environ)
            for key in (DIRECTORY_ENV, 'HYBRID_DIVERGENCE_CONTROL', 'HYBRID_PERF_CONTROL',
                        'SGLANG_DSPARK_HYBRID_CONFIG', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE',
                        'LOCAL_WORLD_SIZE', 'GROUP_RANK'):
                env.pop(key, None)
            env.update(SGLANG_RAGGED_VERIFY_MODE='static', SGLANG_DSPARK_USE_GREEDY_DRAFT='1',
                       SGLANG_JIT_DEEPGEMM_FAST_WARMUP='1', SGLANG_DSPARK_DEBUG_DUMP='core,reqs')
            env['PYTHONPATH'] = os.pathsep.join([str(private / 'python'), str(private / 'trainer'),
                                               str(PRIOR), env.get('PYTHONPATH', '')])
            (folder / 'verify-cycles').mkdir()
            env[DIRECTORY_ENV] = str(folder / 'verify-cycles')
            if variant == 'hybrid':
                config = folder / 'hybrid-config.json'
                write(config, dict(mode='extension', calibrator=str(calibrator),
                    extra_budget_per_request=15, slot_price=0.0, draft_graph=True,
                    fused_verify=True, compact_verify=True, fused_verify_io=True, lookahead_verify=True))
                env['SGLANG_DSPARK_HYBRID_CONFIG'] = str(config)
            argv = context.server_command(args.model, variant, 30000)
            write(folder / 'launch.json', dict(command=argv, environment={k: v for k, v in env.items()
                if k.startswith(('SGLANG_', 'HYBRID_', 'PYTHONPATH'))}))
            log = (folder / 'server.log').open('x')
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                started = time.monotonic()
                while time.monotonic() - started < 1800:
                    if process.poll() is not None:
                        raise RuntimeError(f'{variant} server exited {process.returncode}')
                    try:
                        response = requests.get('http://127.0.0.1:30000/get_server_info', timeout=5)
                        if response.ok:
                            write(folder / 'server-info.json', response.json())
                            print('SERVER_READY', variant, flush=True)
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError('server readiness')
                evaluate(args, folder, 'warmup', [rows[0]], max_new_tokens=32)
                results[variant] = evaluate(args, folder, 'measured', rows)
                # Retrieving the native dump flushes the last pending observation.
                response = requests.get('http://127.0.0.1:30000/server_info', timeout=120)
                response.raise_for_status()
                info = response.json()
                dumps = [state['dspark_info_record'] for state in info['internal_states']
                         if 'dspark_info_record' in state]
                assert len(dumps) == 1 and dumps[0]['records'], 'native decision telemetry missing'
                write(folder / 'decision-records.json', dumps[0])
                if variant == 'hybrid':
                    results[variant]['sampling_smoke'] = evaluate(args, folder, 'sampling-smoke',
                        [rows[0]], temperature=0.7, max_new_tokens=32)
                    results[variant]['greedy_recovery'] = evaluate(args, folder, 'greedy-recovery',
                        [rows[0]], max_new_tokens=32)
                    response = requests.get('http://127.0.0.1:30000/server_info', timeout=120)
                    response.raise_for_status()
                    dumps = [state['dspark_info_record'] for state in response.json()['internal_states']
                             if 'dspark_info_record' in state]
                    write(folder / 'decision-records-after-smoke.json', dumps[0])
            finally:
                stop(process, log)
    finally:
        write(output / 'summary.json', dict(results=results, same_allocation=True,
            server_order=list(runtimes), numerical_equivalence_tested=False,
            scope='acceptance counts on 121 frozen DeNovoSWE prefixes; no numerical differential'))


if __name__ == '__main__':
    main()
