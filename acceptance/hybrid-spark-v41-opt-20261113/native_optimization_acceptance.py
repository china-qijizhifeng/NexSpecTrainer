"""Compare pre-optimization, static optimized and compact native Hybrid serving.

Use one fixed eight-H200 allocation and nsp evaluations. Inputs are chosen by
frozen ID before serving, two per original 8K bin. This is a regression pilot.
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

PRIOR = Path(__file__).resolve().parents[1] / 'hybrid-spark-v41-20261112'
sys.path.insert(0, str(PRIOR))
import long_context_acceptance as context
from full_model_acceptance import compare_outputs, nsp_run, run, sha, stop, write
from native_cycle_hook import DIRECTORY_ENV, install, load_cycles
from specforge.hybrid.runtime_patch import apply_bundle


def launch(model, folder, config, pythonpath, port, timeout):
    try:
        requests.get(f'http://127.0.0.1:{port}/get_server_info', timeout=2)
    except requests.RequestException:
        pass
    else:
        raise RuntimeError('dedicated port occupied')
    env = os.environ.copy()
    for key in (DIRECTORY_ENV, 'SGLANG_DSPARK_HYBRID_CONFIG', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK'):
        env.pop(key, None)
    env.update(SGLANG_DSPARK_HYBRID_CONFIG=str(config), SGLANG_RAGGED_VERIFY_MODE='static',
        SGLANG_DSPARK_USE_GREEDY_DRAFT='1', SGLANG_JIT_DEEPGEMM_FAST_WARMUP='1', PYTHONPATH=pythonpath)
    (folder/'verify-cycles').mkdir()
    env[DIRECTORY_ENV] = str(folder/'verify-cycles')
    argv = context.server_command(model, 'hybrid', port)
    write(folder/'launch.json', dict(command=argv, environment={k:v for k,v in env.items()
        if k.startswith(('SGLANG_', 'PYTHONPATH', 'HYBRID_ACCEPTANCE_'))}))
    log = (folder/'server.log').open('x')
    process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    started = time.monotonic()
    try:
        while time.monotonic()-started < timeout:
            if process.poll() is not None:
                raise RuntimeError(f'server exited {process.returncode}: {folder}')
            try:
                response = requests.get(f'http://127.0.0.1:{port}/get_server_info', timeout=5)
                if response.ok:
                    write(folder/'server-info.json', response.json())
                    write(folder/'readiness.json', dict(seconds=time.monotonic()-started))
                    return process, log
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError('server readiness timed out')
    except BaseException:
        stop(process, log)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--dataset-manifest', type=Path, required=True)
    parser.add_argument('--calibrator', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=30000)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--variants', nargs='+', choices=('before', 'graph', 'static', 'compact'),
                        default=['before', 'static', 'compact'])
    args = parser.parse_args()
    if args.variants[0] != 'before' or len(set(args.variants)) != len(args.variants) or len(args.variants) < 2:
        parser.error('variants require before first and at least one unique comparison')
    source = Path(__file__).resolve().parents[2]
    baseline_commit = subprocess.check_output(['git','-C',str(args.baseline_source),'rev-parse','HEAD'],text=True).strip()
    assert baseline_commit == '0ec794c0a506db753015a5eb2573232c59da463d'
    assert not subprocess.check_output(['git','-C',str(args.baseline_source),'status','--porcelain','--untracked-files=all'],text=True).strip()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = output/'all-inputs'
    frozen.mkdir()
    prompts = context.load_frozen_prompts(args.model,args.prompts,args.dataset_manifest,frozen)
    selected=[]
    for lower in range(0,65537,8192):
        rows=sorted((r for r in prompts if r['provenance']['ctx_bin']['lower']==lower), key=lambda r:r['id'])
        selected.extend(rows[:2])
    assert len(selected)==18
    measured=output/'measured-prompts.jsonl'
    measured.write_text(''.join(json.dumps(r)+'\n' for r in selected))
    calibrator=context.freeze_calibrator(args.model,args.calibrator,output)
    write(output/'inputs.json',dict(source_prompts_sha256=sha(args.prompts), selected_sha256=sha(measured),
        selection='first two IDs in each original 8K bin; no serving results used',
        samples=[dict(id=r['id'],tokens=len(r['input_ids']),provenance=r['provenance']) for r in selected]))
    identity=context.serving_checkpoint_identity(args.model)
    write(output/'checkpoint-identity.json',identity)
    if args.preflight_only:
        print(json.dumps(dict(preflight_passed=True,samples=18)))
        return
    installed=Path(importlib.util.find_spec('sglang').origin).parent
    sglang_root=installed.parent.parent
    assert (sglang_root/'python/sglang').resolve()==installed.resolve()
    # Each server imports one private copy of the original image source. The
    # selected NexSpecTrainer worktrees remain unchanged throughout the run.
    base_native=output/'runtime-before'
    shutil.copytree(installed,base_native/'python/sglang',symlinks=True,
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    before_bundle=args.baseline_source/'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
    after_bundle=source/'patches/sglang/v41-hybrid-spark-38d9e4a3fe'
    write(output/'patch-before.json',apply_bundle(base_native,before_bundle,execute=True))
    write(output/'patch-after.json',apply_bundle(sglang_root,after_bundle,execute=True))
    install(base_native/'python/sglang',output/'instrumentation-before.json')
    install(installed,output/'instrumentation-after.json')
    results,outputs,cycles,comparisons={},{},{},{}
    passed=False
    error=None
    tail=os.environ.get('PYTHONPATH','')
    try:
        for variant in args.variants:
            folder=output/variant
            folder.mkdir()
            config=folder/'hybrid-config.json'
            settings=dict(mode='hybrid',calibrator=str(calibrator),extra_budget_per_request=15,slot_price=0.0)
            if variant!='before':
                settings.update(draft_graph=True,fused_verify=variant!='graph',compact_verify=variant=='compact')
            write(config,settings)
            native=base_native/'python' if variant=='before' else sglang_root/'python'
            trainer=args.baseline_source if variant=='before' else source
            pythonpath=os.pathsep.join((str(native),str(PRIOR),str(trainer),tail))
            process,log=launch(args.model,folder,config,pythonpath,args.port,5400)
            try:
                base=[sys.executable,'-m','specforge.nsp.cli','--root',str(folder/'nsp')]
                context.MAX_NEW_TOKENS=256
                status,result,attempt=context.evaluate(base,args.model,'hybrid',folder,measured,args.port)
                results[variant]=dict(run_id=status['id'],result=result['stages']['serving'])
                outputs[variant]=list(map(json.loads,(attempt/'requests.jsonl').read_text().splitlines()))
                observed=[load_cycles(folder/'verify-cycles',row,15) for row in outputs[variant]]
                write(folder/'observed-measured-cycles.json',observed)
                cycles[variant]=context.summarize_cycles(observed,selected)
                write(folder/'cycle-summary.json',cycles[variant])
                assert context.serving_checkpoint_identity(args.model)==identity
            finally:
                stop(process,log)
            if variant!='before':
                comparisons['before-vs-'+variant]=compare_outputs(outputs['before'],outputs[variant],output/('before-vs-'+variant+'.json'))
        passed=all(comparisons.values())
        if not passed:
            raise RuntimeError('optimization token equality failed; original outputs retained')
    except BaseException as caught:
        error=dict(type=type(caught).__name__,message=str(caught))
        raise
    finally:
        write(output/'summary.json',dict(passed=passed,error=error,results=results,cycles=cycles,comparisons=comparisons,
            all_variants_same_allocation=True,baseline_source_commit=baseline_commit,
            variants=args.variants,
            measured_requests=18,max_new_tokens=256,temperature=0,
            claim_limit='small DeNovo regression pilot; compact shape may alter numerical output; no SWE success metric'))


if __name__=='__main__':
    main()
