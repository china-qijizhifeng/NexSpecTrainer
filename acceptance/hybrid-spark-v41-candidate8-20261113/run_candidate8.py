"""Compare fixed16, fixed8 and compact6/16 on frozen DeNovoSWE 8K bins.

Each variant runs unobserved requests, event-timed requests, then a bounded
64K rank-0 CPU/CUDA trace. nsp owns every evaluation. Profiled throughput is never
reported as serving performance. All runtime instrumentation is run-private.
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
COMPACT = HERE.parent / 'hybrid-spark-v41-compact-20261113'
sys.path.insert(0, str(COMPACT))
sys.path.insert(0, str(PRIOR))
from candidate_width import install as install_candidate_width
import long_context_acceptance as context
from full_model_acceptance import compare_outputs, nsp_run, stop, write, sha
from native_cycle_hook import DIRECTORY_ENV, install as install_cycles
from perf_hook import CONTROL_ENV, instrument
from native_contract import check_forward, check_graph, check_staging, check_admission, check_sparse_requests, check_sparse_metadata
from specforge.hybrid.runtime_patch import apply_bundle


def atomic_control(path, value):
    temporary = path.with_suffix('.tmp')
    write(temporary, value)
    os.replace(temporary, path)


def evaluate(args, folder, variant, label, rows):
    phase = folder / label
    phase.mkdir()
    inputs = phase / 'prompts.jsonl'
    inputs.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    config = dict(metrics=['al', 'performance'], seed=42,
        serving=dict(protocol='native', url='http://127.0.0.1:30000', model='deepseek-v4.1-flash',
            checkpoint_field='model_path', prompts=str(inputs), max_new_tokens=256,
            timeout=900, concurrency=1, warmup_requests=0,
            expected_server_args=dict(model_path=str(args.model), random_seed=42,
                                      speculative_algorithm='DSPARK',
                                      speculative_num_draft_tokens=8 if variant == 'candidate8' else 16)))
    config_path = phase / 'eval.json'
    write(config_path, config)
    base = [sys.executable, '-m', 'specforge.nsp.cli', '--root', str(folder / 'nsp')]
    status, result, attempt = nsp_run(base,
        ['eval', str(args.model), '-c', str(config_path), '--name', variant + '-' + label,
         '--request-id', variant + '-' + label], phase, 'eval')
    rows = [json.loads(line) for line in (attempt / 'requests.jsonl').read_text().splitlines()]
    write(phase / 'result.json', dict(run_id=status['id'], result=result, requests=rows))
    print('PROFILE_REQUEST_COMPLETE', variant, label,
          json.dumps([dict(id=row['sample_id'], output_tokens=len(row['output_ids'])) for row in rows]), flush=True)
    return rows


def private_runtime(args, output, variant, installed):
    private = output / ('runtime-' + variant)
    shutil.copytree(installed, private / 'python/sglang', symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    trainer = SOURCE
    shutil.copytree(trainer / 'specforge', private / 'trainer/specforge',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    bundle = trainer / 'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
    write(output / ('patch-' + variant + '.json'), apply_bundle(private, bundle, execute=True))
    install_candidate_width(private / 'trainer', output / ('candidate-width-' + variant + '.json'))
    instrument(private / 'python/sglang', private / 'trainer', output / ('instrumentation-' + variant + '.json'))
    install_cycles(private / 'python/sglang', output / ('cycles-' + variant + '.json'))
    return private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline-source', 'prompts', 'calibrator', 'model', 'output-dir'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--variants', nargs='+', choices=('fixed16', 'candidate8', 'compact'),
                        default=['fixed16', 'candidate8', 'compact'])
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    selected = []
    for lower in range(0, 65537, 8192):
        rows = sorted((r for r in original if r['provenance']['ctx_bin']['lower'] == lower), key=lambda r: r['id'])
        selected.append(rows[0])
    assert len(selected) == 9 and len({row['id'] for row in selected}) == 9
    assert all(len(row['input_ids']) + 256 <= context.CONTEXT_LENGTH for row in selected)
    commit = subprocess.check_output(['git', '-C', str(args.baseline_source), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == '0ec794c0a506db753015a5eb2573232c59da463d'
    calibrator = context.freeze_calibrator(args.model, args.calibrator, output)
    write(output / 'inputs.json', dict(source_prompts_sha256=sha(args.prompts), baseline_commit=commit,
        samples=[dict(id=r['id'], tokens=len(r['input_ids']), bin=r['provenance']['ctx_bin']) for r in selected],
        selection='first lexicographic frozen ID per original 8K context bin; no output selection',
        event_samples=16, trace_samples=12, warmup_cycles=8, max_new_tokens=256,
        claim_limit='width8 pilot; same chain truncated after selection; eight rows include anchor; output equality is independent',
        primary_bin=8, measurement_order=[8, *range(8)], mtp_horizon=5, scan_horizon=15))
    installed = Path(importlib.util.find_spec('sglang').origin).parent
    runtimes = {variant: private_runtime(args, output, variant, installed)
                for variant in args.variants}
    compact_root = runtimes.get('compact', next(iter(runtimes.values())))
    write(output / 'cpu-native-contract.json', dict(
        staging=check_staging(compact_root, 'cpu'), admission=check_admission(compact_root),
        forward_and_commit=check_forward(compact_root, 'cpu'),
        sparse_request_indices=check_sparse_requests(compact_root, 'cpu'),
        sparse_metadata_wiring=check_sparse_metadata(compact_root, 'cpu')))
    # Validate the actual CLI in the selected source/image before GPU submission.
    for command in (['--help'], ['train', '--help'], ['eval', '--help']):
        subprocess.run([sys.executable, '-m', 'specforge.nsp.cli', *command], check=True, stdout=subprocess.DEVNULL)
    if args.preflight_only:
        print('CPU_PREFLIGHT_PASSED', json.dumps(dict(bins=9, variants=list(runtimes))), flush=True)
        return
    contract = dict(staging=check_staging(compact_root, 'cuda'),
                    admission=check_admission(compact_root),
                    forward_and_commit=check_forward(compact_root, 'cuda'),
                    graph_replay=check_graph(compact_root),
                    sparse_request_indices=check_sparse_requests(compact_root, 'cuda'),
                    sparse_metadata_wiring=check_sparse_metadata(compact_root, 'cuda'))
    write(output / 'gpu-native-contract.json', contract)
    print('GPU_NATIVE_CONTRACT_PASSED', json.dumps(contract), flush=True)
    results = {}
    try:
        for variant, private in runtimes.items():
            folder = output / variant
            folder.mkdir()
            control = folder / 'perf-control.json'
            atomic_control(control, dict(mode='off'))
            env = dict(os.environ)
            for key in (DIRECTORY_ENV, 'HYBRID_DIVERGENCE_CONTROL', 'SGLANG_DSPARK_HYBRID_CONFIG',
                        'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK'):
                env.pop(key, None)
            env.update(SGLANG_RAGGED_VERIFY_MODE='static', SGLANG_DSPARK_USE_GREEDY_DRAFT='1',
                       SGLANG_JIT_DEEPGEMM_FAST_WARMUP='1')
            env[CONTROL_ENV] = str(control)
            env['PYTHONPATH'] = os.pathsep.join([str(private / 'python'), str(private / 'trainer'),
                str(HERE), str(COMPACT), str(PRIOR), env.get('PYTHONPATH', '')])
            (folder / 'verify-cycles').mkdir()
            env[DIRECTORY_ENV] = str(folder / 'verify-cycles')
            if variant != 'dspark':
                config = folder / 'hybrid-config.json'
                width = 8 if variant == 'candidate8' else 16
                settings = dict(mode='hybrid', calibrator=str(calibrator),
                    extra_budget_per_request=width-1, slot_price=0.0, experimental_verify_rows=width)
                settings.update(draft_graph=True, fused_verify=False, compact_verify=variant=='compact')
                write(config, settings)
                env['SGLANG_DSPARK_HYBRID_CONFIG'] = str(config)
            probe = subprocess.run([sys.executable, '-c',
                'import perf_hook, native_cycle_hook; from pathlib import Path; '
                'from specforge.hybrid import config; c=config.load_config(); '
                f'assert (c.verify_width,c.model_horizon,c.max_draft)==({width},5,15); '
                f'assert Path(perf_hook.__file__).resolve()==Path({str(COMPACT / "perf_hook.py")!r}).resolve(); '
                f'assert Path(config.__file__).resolve()==Path({str(private / "trainer/specforge/hybrid/config.py")!r}).resolve(); '
                'print("SERVER_BOOTSTRAP_PASSED", c.verify_width)'],
                env=env, cwd=private, capture_output=True, text=True)
            write(folder / 'server-bootstrap.json', dict(returncode=probe.returncode,
                stdout=probe.stdout, stderr=probe.stderr))
            if probe.returncode:
                raise RuntimeError('private server bootstrap failed before loading model: ' + probe.stderr)
            print(probe.stdout, flush=True)
            argv = context.server_command(args.model, 'dspark' if variant == 'dspark' else 'hybrid', 30000)
            argv += ['--speculative-num-draft-tokens', str(8 if variant == 'candidate8' else 16)]
            write(folder / 'launch.json', dict(command=argv, environment={k:v for k,v in env.items()
                if k.startswith(('SGLANG_', 'HYBRID_', 'PYTHONPATH'))}))
            log = (folder / 'server.log').open('x')
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                started = time.monotonic()
                while time.monotonic() - started < 1800:
                    if process.poll() is not None:
                        raise RuntimeError(f'{variant} server exited {process.returncode}')
                    try:
                        response = requests.get('http://127.0.0.1:30000/get_server_info', timeout=3)
                        if response.ok:
                            write(folder / 'server-info.json', response.json())
                            print('SERVER_READY', variant, flush=True)
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError('server readiness')
                evaluate(args, folder, variant, 'warmup', [selected[8]])
                unobserved = evaluate(args, folder, variant, 'unobserved', [selected[8], *selected[:8]])
                replicate = evaluate(args, folder, variant, 'unobserved-repeat', list(reversed([selected[8], *selected[:8]])))
                results[variant] = dict(unobserved_requests=unobserved, repeat_requests=replicate)
                for index in [8, *range(8)]:
                    row = selected[index]
                    label = f'events-bin-{index:02d}'
                    atomic_control(control, dict(mode='events', output=str(folder / label), warmup=8, samples=16))
                    evaluate(args, folder, variant, label, [row])
                    expected = folder / label / 'events-rank-0.json'
                    for retry in range(3):
                        if expected.is_file():
                            break
                        # A short EOS may leave fewer cycles than the bounded
                        # capture needs. Continue on this same frozen prefix;
                        # retain the individual request receipts and boundaries.
                        evaluate(args, folder, variant, label + f'-continue-{retry+1}', [row])
                    if not expected.is_file() or len(json.loads(expected.read_text())['cycles']) != 16:
                        raise RuntimeError(f'not enough cycles for event capture: {label}')
                for index in (8,):
                    label = f'trace-bin-{index:02d}'
                    atomic_control(control, dict(mode='trace', output=str(folder / label), warmup=8, samples=12))
                    evaluate(args, folder, variant, label, [selected[index]])
                    expected = folder / label / 'rank-0.trace.json.gz'
                    for retry in range(3):
                        if expected.is_file():
                            break
                        evaluate(args, folder, variant, label + f'-continue-{retry+1}', [selected[index]])
                    if not expected.is_file():
                        raise RuntimeError(f'bounded trace missing: {label}')
                atomic_control(control, dict(mode='off'))
            finally:
                stop(process, log)
    finally:
        equalities = {}
        for variant, value in results.items():
            equalities[variant + '-repeat'] = compare_outputs(value['unobserved_requests'],
                value['repeat_requests'], output / (variant + '-repeat.json'))
        if 'fixed16' in results:
            for variant in ('candidate8', 'compact'):
                if variant in results:
                    equalities['fixed16-vs-' + variant] = compare_outputs(
                        results['fixed16']['unobserved_requests'], results[variant]['unobserved_requests'],
                        output / ('fixed16-vs-' + variant + '.json'))
        write(output / 'summary.json', dict(results=results, same_allocation=True,
            strict_equalities=equalities, fused_verify=False,
            candidate8_semantics='8 target rows = 1 anchor + at most 7 selected candidates; MTP head remains 5',
            scope='candidate width ablation; profiled requests perturb timing; no SWE metric'))
    if not equalities or not all(equalities.values()):
        raise RuntimeError('strict output equality failed; every scheduled evaluation ran; all artifacts retained')


if __name__ == '__main__':
    main()
