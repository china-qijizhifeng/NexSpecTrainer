"""Compare synchronous exact caps with nonblocking lookahead on frozen validation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]
BENCH = HERE.parent / "calibrated-throughput"
sys.path.insert(0, str(BENCH))
import run_benchmark as bench
from analyze_benchmark import analyze

ORDER = ["new-1", "old-1", "old-2", "new-2"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prompts", "prompt-manifest", "new-calibrator", "sps-table", "model", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--runtime-baseline", help="Immutable trainer revision for the old variant")
    parser.add_argument("--rightsize-baseline", action="store_true")
    parser.add_argument("--passes", type=int, choices=(2, 4), default=4)
    parser.add_argument("--diagnostic-decisions", action="store_true")
    parser.add_argument("--diagnostic-requests", type=int, default=2)
    args = parser.parse_args()
    order = ORDER[:2] if args.passes == 2 else ORDER
    if args.diagnostic_decisions:
        order = ['new-1']
    args.output_dir = output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = bench.context.load_frozen_prompts(args.model, args.prompts, args.prompt_manifest, output)
    assert len(rows) == 121
    assert bench.sha(args.new_calibrator) == bench.NEW_SHA and bench.sha(args.sps_table) == bench.TABLE_SHA
    calibrator, table = output / "calibrator.json", output / "measured-sps-bs1.json"
    shutil.copy2(args.new_calibrator, calibrator)
    shutil.copy2(args.sps_table, table)
    artifact = json.loads(calibrator.read_text())
    assert artifact["provenance"]["target"] == bench.sha(args.model / "config.json")
    assert artifact["provenance"]["tokenizer"] == bench.sha(args.model / "tokenizer.json")
    heldout_groups = {json.loads(group)[1] for group in artifact["fit"]["validation_source_groups"]}
    experiment = dict(source_commit=subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        calibrator_sha256=bench.NEW_SHA, table_sha256=bench.TABLE_SHA,
        prompts_sha256=bench.sha(args.prompts), server_order=order, repeats=len(order)//2,
        requests_per_pass=121, measured_requests=len(order)*121, max_new_tokens=512, ignore_eos=False,
        concurrency=1, simulation=False, forced_budget=False, numerical_equivalence_tested=False,
        variants=dict(old=dict(rightsize_verify=args.rightsize_baseline, runtime_revision=args.runtime_baseline),
                      new=dict(rightsize_verify=False, lookahead_verify=True, runtime_revision="source_commit")),
        instrumentation="identical CPU commit cadence and core,step_cpu_time; no REQS D2H or CUDA events",
        samples=[dict(id=row["id"], tokens=len(row["input_ids"]), source_group=bench.source_group(row),
            bin=row["provenance"]["ctx_bin"], heldout=bench.source_group(row) in heldout_groups) for row in rows])
    bench.write(output / "experiment.json", experiment)
    private = bench.private_runtime(output)
    runtime = private / 'trainer/specforge/hybrid/sglang_runtime.py'
    tracer = 'decision_trace.py' if args.diagnostic_decisions else 'probe_trace.py'
    runtime.write_text(runtime.read_text() + '\nimport runpy as _probe_runpy\n' +
        '_probe_runpy.run_path(' + repr(str(HERE / tracer)) +
        ')["install"](HybridRuntime)\n')
    experiment['probe'] = dict(requests_per_pass=1, max_new_tokens=512,
        trace='new variants only; methods restored before first measured request')
    bench.write(output / "experiment.json", experiment)
    baseline = private
    if args.runtime_baseline:
        # Give the subprocess a complete private trainer, then replace only the
        # three modules under comparison from the immutable parent revision.
        baseline = output / "runtime-baseline"
        baseline.mkdir()
        for name in ("python", "observer"):
            (baseline / name).symlink_to(private / name, target_is_directory=True)
        shutil.copytree(private / "trainer", baseline / "trainer")
        for name in ("kernels.py", "selection.py", "sglang_runtime.py"):
            relative = "specforge/hybrid/" + name
            raw = subprocess.check_output(["git", "-C", str(SOURCE), "show", args.runtime_baseline + ":" + relative])
            (baseline / "trainer" / relative).write_bytes(raw)
        bench.write(output / "baseline-runtime.json", dict(commit=args.runtime_baseline,
            files={name: bench.sha(baseline / "trainer/specforge/hybrid" / name)
                   for name in ("kernels.py", "selection.py", "sglang_runtime.py")}))
        environment = dict(bench.os.environ)
        environment["PYTHONPATH"] = bench.os.pathsep.join([str(private / "python"), str(private / "trainer"),
            environment.get("PYTHONPATH", "")])
        subprocess.run([sys.executable, str(HERE / "fused_planning_gate.py"),
            "--output", str(output / "fused-planning-gate.json")], env=environment, check=True)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
        str(HERE / "gpu_gate.py"), "--native-root", str(private),
        "--output-dir", str(output / "lookahead-gate")], check=True)
    if args.preflight_only:
        print("TIER_PREFLIGHT_PASSED", flush=True)
        return
    completed = []
    for variant in order:
        group, repeat = variant.split("-")
        folder = output / variant
        bench.write(output / "summary.json", dict(state="running", completed=completed))
        process, log = bench.launch(args, folder, baseline if group == "old" else private, calibrator, table, variant,
            hybrid_overrides=dict(rightsize_verify=group == "old" and args.rightsize_baseline,
                                 lookahead_verify=group == "new"))
        try:
            bench.evaluate(args, folder, variant, "warmup", [rows[0], rows[-1]], tokens=32)
            if not args.diagnostic_decisions:
                bench.evaluate(args, folder, variant, "probe", [rows[0]], tokens=512)
            bench.update_state(receipt_path=folder / "control-updates.jsonl", dspark_clear_info_records=True)
            if args.diagnostic_decisions:
                # Repeat the previously failing prefix, then cover the frozen
                # context range. Keep actual EOS and native AV decisions.
                assert 2 <= args.diagnostic_requests <= len(rows)
                measured = ([rows[0], rows[1]] if args.diagnostic_requests == 2 else
                    [rows[0], rows[0], rows[1], *rows[::max(1, len(rows)//(args.diagnostic_requests-3))]][:args.diagnostic_requests-1]
                    + [rows[-1]])
            else:
                measured = list(reversed(rows)) if repeat == "2" else rows
            bench.evaluate(args, folder, variant, "measured", measured,
                           tokens=512)
            bench.write(folder / "measured/native-records.json", bench.info_payload(bench.fetch_info()))
            completed.append(variant)
            bench.write(output / "summary.json", dict(state="running", completed=completed))
            if args.diagnostic_decisions:
                continue
            stats = analyze(output, partial=True)
            bench.write(output / "analysis.json", stats)
            print("TIER_INTERIM_RESULT", json.dumps(dict(completed=completed,
                populations=stats["populations"], comparisons=stats["comparisons"])), flush=True)
        finally:
            bench.stop(process, log)
    bench.write(output / "summary.json", dict(state="completed", completed=completed))
    if args.diagnostic_decisions:
        print('DECISION_DIAGNOSTIC_COMPLETE', flush=True)
        return
    stats = analyze(output)
    bench.write(output / "analysis.json", stats)
    print("TIER_BENCHMARK_COMPLETE", json.dumps(stats["comparisons"]), flush=True)


if __name__ == "__main__":
    main()
