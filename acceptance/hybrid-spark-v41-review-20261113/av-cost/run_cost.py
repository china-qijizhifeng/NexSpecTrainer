"""Collect native Hybrid AV batch-one SPS costs and validate an actual AV run.

All model load requests use nsp eval. Cost collection uses simulated AL=1 to
control KV growth; serving validation is a fresh real-acceptance server. The
two phases produce separate results and make no numerical differential claim.
"""

from __future__ import annotations

import argparse
import ast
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
SOURCE = HERE.parents[2]
PRIOR = SOURCE / "acceptance/hybrid-spark-v41-20261112"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(PRIOR))

import long_context_acceptance as context
from full_model_acceptance import nsp_run, stop
from specforge.hybrid.config import HybridConfig
from specforge.hybrid.runtime_patch import apply_bundle

from cost_table import WIDTH, fit, forced_fraction, measured_cells, sha, write


def private_runtime(output):
    installed = Path(importlib.util.find_spec("sglang").origin).parent
    private = output / "runtime-av"
    shutil.copytree(installed, private / "python/sglang", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(SOURCE / "specforge", private / "trainer/specforge",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    bundle = SOURCE / "patches/sglang/v41-hybrid-spark-38d9e4a3fe"
    write(output / "patch.json", apply_bundle(private, bundle, execute=True))
    return private


def fetch_info():
    response = requests.get("http://127.0.0.1:30000/server_info", timeout=120)
    response.raise_for_status()
    return response.json()


def info_payload(info):
    payloads = [state["dspark_info_record"] for state in info.get("internal_states", [])
                if "dspark_info_record" in state]
    if len(payloads) != 1:
        raise ValueError("exactly one DP-rank SPS record feed is required")
    return payloads[0]


def update_state(*, receipt_path=None, **values):
    # The scheduler handler accepts None internally, but the native HTTP
    # SetInternalStateReq schema is Dict[str, Union[int,float]]. JSON null
    # never reaches that handler. Actual AV uses a fresh process's None default.
    if "dspark_force_budget_frac" in values and values["dspark_force_budget_frac"] is None:
        raise ValueError("native HTTP cannot reset forced fraction with null; launch a fresh adaptive server")
    response = requests.post("http://127.0.0.1:30000/set_internal_state",
                             json={"server_args": values}, timeout=120)
    response.raise_for_status()
    payload = response.json()
    # The native HTTP endpoint reduces each SetInternalStateReqOutput to its
    # boolean updated field, returning a list even for one DP rank. Truthy
    # numbers, strings, nested error payloads and an empty list are not ACKs.
    if not isinstance(payload, list) or not payload or any(rank is not True for rank in payload):
        raise RuntimeError(f"native worker rejected {values}: {payload}")
    readback = info_payload(fetch_info())
    if values.get("dspark_clear_info_records") is True and readback["records"]:
        raise RuntimeError("native worker acknowledged clear but retained decode records")
    receipt = dict(requested=values, native_updated=payload,
        readback_record_count=len(readback["records"]),
        force_budget_readback="not exposed by server_info; validated by per-request native budget/M/graph records")
    if receipt_path is not None:
        with Path(receipt_path).open("a") as stream:
            stream.write(json.dumps(receipt) + "\n")
    return receipt


def launch(args, output, private, calibrator, table, *, simulation):
    try:
        requests.get("http://127.0.0.1:30000/server_info", timeout=2)
    except requests.ConnectionError:
        pass
    else:
        raise RuntimeError("dedicated AV port is already occupied")
    output.mkdir()
    hybrid = dict(mode="extension", calibrator=str(calibrator),
                  extra_budget_per_request=None, slot_price=0.0, draft_graph=True,
                  fused_verify=True, compact_verify=True, fused_verify_io=True,
                  lookahead_verify=False)
    config = output / "hybrid-config.json"
    HybridConfig(**hybrid).coefficients()
    write(config, hybrid)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SGLANG_", "HYBRID_"))
           and key not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK")}
    env.update(SGLANG_RAGGED_VERIFY_MODE="compact", SGLANG_DSPARK_USE_GREEDY_DRAFT="1",
               SGLANG_JIT_DEEPGEMM_FAST_WARMUP="1", SGLANG_DSPARK_DEBUG_DUMP="core,step_cpu_time",
               SGLANG_DSPARK_HYBRID_CONFIG=str(config))
    if simulation:
        env["SGLANG_SIMULATE_ACC_LEN"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(private / "python"), str(private / "trainer"),
                                       str(PRIOR), env.get("PYTHONPATH", "")])
    command = context.server_command(args.model, "hybrid", 30000)
    # Per-step stderr formatting is avoidable host overhead. Both collection
    # and actual AV validation keep the same sparse decode logging setting.
    command[command.index("--decode-log-interval") + 1] = "1000000"
    command += ["--speculative-dspark-sps-table-path", str(table)]
    write(output / "launch.json", dict(command=command, environment={key: value for key, value in env.items()
        if key.startswith(("SGLANG_", "HYBRID_", "PYTHONPATH"))}, simulated_accept_length=1 if simulation else None))
    log = (output / "server.log").open("x")
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(output / "server-process.json", dict(pid=process.pid, fresh_process=True))
    started = time.monotonic()
    try:
        while time.monotonic() - started < 1800:
            if process.poll() is not None:
                raise RuntimeError(f"server exited {process.returncode}; inspect {output / 'server.log'}")
            try:
                info = fetch_info()
                payload = info_payload(info)
                if (payload["mode"] != "compact" or payload["verify_num_draft_tokens"] != WIDTH
                        or payload.get("simulate_acc_len") != (1.0 if simulation else None)):
                    raise ValueError("native server cost/actual-acceptance mode differs")
                write(output / "server-info.json", info)
                write(output / "readiness.json", dict(seconds=time.monotonic() - started))
                print("SERVER_READY", output.name, flush=True)
                return process, log
            except requests.RequestException:
                time.sleep(2)
        raise TimeoutError("server readiness")
    except BaseException:
        stop(process, log)
        raise


def evaluate(args, output, label, rows, *, tokens, ignore_eos=False):
    phase = output / label
    phase.mkdir()
    prompts = phase / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = phase / "eval.json"
    write(config, dict(metrics=["performance"], seed=42,
        serving=dict(protocol="native", url="http://127.0.0.1:30000", model="deepseek-v4.1-flash",
            checkpoint_field="model_path", prompts=str(prompts), temperature=0.0, max_new_tokens=tokens,
            ignore_eos=ignore_eos,
            timeout=2400, concurrency=1, warmup_requests=0,
            expected_server_args=dict(model_path=str(args.model), random_seed=42,
                speculative_algorithm="DSPARK", speculative_num_draft_tokens=16,
                max_running_requests=1, disable_radix_cache=True))))
    base = [sys.executable, "-m", "specforge.nsp.cli", "--root", str(output / "nsp")]
    status, result, attempt = nsp_run(base,
        ["eval", str(args.model), "-c", str(config), "--name", output.name + "-" + label,
         "--request-id", output.name + "-" + label], phase, "eval")
    receipts = [json.loads(line) for line in (attempt / "requests.jsonl").read_text().splitlines()]
    write(phase / "result.json", dict(run_id=status["id"], result=result))
    shutil.copy2(attempt / "requests.jsonl", phase / "requests.jsonl")
    payload = info_payload(fetch_info())
    write(phase / "native-records.json", payload)
    return receipts, payload


def validation_summary(payload, receipts, table):
    if payload.get("simulate_acc_len") is not None:
        raise ValueError("actual AV validation still has simulated acceptance enabled")
    rows = [record for record in payload["records"]
            if record.get("predicted_step_ms") is not None]
    if not rows:
        raise ValueError("no native predicted costs: AV table may not be active")
    for row in rows:
        budget = row["budget"]
        expected_ms = 1000 / table["sample_steps_per_sec"][budget]
        if row["num_running_reqs"] != 1 or abs(row["predicted_step_ms"] - expected_ms) > 1e-6:
            raise ValueError("native AV prediction disagrees with the loaded cost table")
        # The exact forced branch emits only a budget and leaves both
        # predicted fields None. These values prove the adaptive path ran.
        if row.get("predicted_theta") is None:
            raise ValueError("actual AV lacks native adaptive-planner theta evidence")
        if row["num_verify_tokens"] != (6 if budget + 1 <= 6 else 16):
            raise ValueError("actual AV budget used an unexpected graph tier")
    budgets = sorted({row["budget"] for row in rows})
    if len(budgets) < 2 or not any(value < 15 for value in budgets):
        raise ValueError("actual AV did not produce variable adaptive budgets below verify-all")
    from cost_table import error_stats, split_request_steps
    # Native step_cpu_ms is an interval between adjacent host observations.
    # Keep only stable-budget neighbors inside a prefill-separated request,
    # excluding initial/tail steps and transitions between graph tiers.
    relative = []
    for group in split_request_steps(payload["records"]):
        for previous, current in zip(group[8:-3], group[9:-2]):
            ms, prediction = current.get("step_cpu_ms"), current.get("predicted_step_ms")
            if (ms and prediction and previous.get("budget") == current.get("budget")
                    and previous.get("num_verify_tokens") == current.get("num_verify_tokens")):
                relative.append(abs(prediction - ms) / ms)
    if not relative:
        raise ValueError("no steady same-budget adjacent steps for native cost validation")
    return dict(state="real_acceptance_serving_completed", simulation=False,
        forced_budget=False, requests=len(receipts), output_tokens=sum(row["completion_tokens"] for row in receipts),
        verify_cycles=sum(row["meta_info"]["spec_verify_ct"] for row in receipts),
        observed_budgets=budgets, observed_graph_tiers=sorted({row["num_verify_tokens"] for row in rows}),
        adaptive_decision_cycles=len(rows),
        unforced_evidence="fresh worker/planner None defaults; no force commands in actual phase; native predicted_step_ms/theta exist only on adaptive branch; variable budgets",
        prediction_error_vs_host_cadence=error_stats(relative),
        prediction_error_scope="same-budget adjacent steps per request, excluding first8/last2; host cadence is not GPU span",
        scope="native AV integration and cost-prediction evidence on one prefix per context bin; no baseline speedup or numerical differential")


def fresh_adaptive_evidence(private, output, process):
    components = private / "python/sglang/srt/speculative/dspark_components"
    checked = {}
    for name, class_name, attribute in (
        ("dspark_worker_v2.py", "DSparkWorkerV2", "_forced_budget_frac"),
        ("dspark_planner.py", "HostConfidenceBudgetPlanner", "forced_budget_frac"),
    ):
        source = components / name
        module = ast.parse(source.read_text())
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        defaults = [node for node in ast.walk(init) if isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Attribute) and node.target.attr == attribute]
        if len(defaults) != 1 or not isinstance(defaults[0].value, ast.Constant) or defaults[0].value.value is not None:
            raise ValueError("fresh native worker/planner forced-fraction default is not None")
        checked[name] = dict(sha256=sha(source), attribute=attribute, default=None)
    info = fetch_info()
    payload = info_payload(info)
    launch_receipt = json.loads((output / "launch.json").read_text())
    diagnostics = dict(process_exit_code=process.poll(),
        native_initial_records=len(payload["records"]),
        simulate_acc_len=payload.get("simulate_acc_len"),
        simulation_environment={key: value for key, value in launch_receipt["environment"].items()
                                if "SIMULATE" in key})
    invalid = (diagnostics["process_exit_code"] is not None
               or diagnostics["simulate_acc_len"] is not None
               or bool(diagnostics["simulation_environment"]))
    # /server_info can answer while the native built-in generation warmup is
    # running. Its decode records do not imply forced or simulated acceptance.
    # The nsp warmup drains before explicit clear + exact empty-record readback.
    receipt = dict(state="rejected" if invalid else "fresh_adaptive_defaults_attested", pid=process.pid,
        forced_fraction_endpoint_command_sent=False, **diagnostics,
        startup_records_scope="native startup work; excluded by clear after completed nsp warmup",
        source_defaults=checked,
        readback_scope="fraction is not exposed by native server_info; adaptive decisions verified after requests")
    write(output / "fresh-server-info.json", info)
    write(output / "adaptive-startup.json", receipt)
    if invalid:
        raise ValueError("actual AV startup rejected: " + json.dumps(diagnostics))
    return receipt


def validate_actual(args, output, private, calibrator, table, report, rows, *, expected_info):
    from resume_costs import compare_server_info
    validation = output / "actual-av"
    process, log = launch(args, validation, private, calibrator, table, simulation=False)
    try:
        write(validation / "runtime-config-check.json", compare_server_info(
            expected_info, json.loads((validation / "server-info.json").read_text())))
        fresh_adaptive_evidence(private, validation, process)
        evaluate(args, validation, "warmup", [rows[0]], tokens=32)
        # This phase deliberately never sends the force-fraction key. The
        # only worker command is clear, whose success has an exact readback.
        update_state(receipt_path=validation / "control-updates.jsonl", dspark_clear_info_records=True)
        receipts, payload = evaluate(args, validation, "measured", rows, tokens=512)
        summary = validation_summary(payload, receipts, json.loads(table.read_text()))
        write(output / "actual-av-validation.json", summary)
        write(output / "summary.json", dict(state="completed", cost_cells=report["cells"],
            native_load_checked=True, actual_av=summary, table=str(table),
            table_sha256=sha(table), num_running_reqs=1,
            costs_reused=args.actual_only, actual_source_commit=subprocess.check_output(
                ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
            numerical_equivalence_tested=False, baseline_speedup_measured=False))
        print("AV_COST_COMPLETE", json.dumps(dict(cells=report["cells"], table=str(table),
              observed_budgets=summary["observed_budgets"])), flush=True)
    finally:
        stop(process, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prompts", "prompt-manifest", "calibrator", "model", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--actual-only", action="store_true",
        help="reuse only the pinned complete measured sweep and run fresh actual AV validation")
    parser.add_argument("--resume-cost-dir", type=Path,
        help="complete r3 full-model output; required with --actual-only")
    args = parser.parse_args()
    if args.actual_only != (args.resume_cost_dir is not None):
        parser.error("--actual-only and --resume-cost-dir must be supplied together")
    if args.repeats < 3 or args.output_tokens < 80:
        raise ValueError("at least three repeats and 80 output tokens are required")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    all_rows = context.load_frozen_prompts(args.model, args.prompts, args.prompt_manifest, output)
    selected = {}
    for row in sorted(all_rows, key=lambda row: row["id"]):
        selected.setdefault(row["provenance"]["ctx_bin"]["lower"], row)
    rows = [selected[lower] for lower in sorted(selected)]
    if sorted(selected) != list(range(0, 65537, 8192)):
        raise ValueError("expected all nine frozen 8K bins")
    calibrator = output / "frozen-ngram-calibrator.json"
    shutil.copy2(args.calibrator, calibrator)
    calibration = json.loads(calibrator.read_text())
    for key, name in (("target", "config.json"), ("tokenizer", "tokenizer.json")):
        if calibration["provenance"][key] != sha(args.model / name):
            raise ValueError("calibrator model/tokenizer provenance differs")
    if calibration["provenance"].get("temperature") != 0:
        raise ValueError("greedy calibrator required")
    HybridConfig(calibrator=str(calibrator)).coefficients()
    if args.actual_only:
        from resume_costs import freeze, runtime_identity
        pins, report = freeze(args.resume_cost_dir, output, args, rows)
        write(output / "actual-experiment.json", dict(state="prepared_actual_only",
            source_commit=subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
            driver_sha256=sha(__file__), resume_auditor_sha256=sha(HERE / "resume_costs.py"),
            origin_receipt_sha256=sha(HERE / "resume-cost-origin.json"),
            cost_source_commit=pins["source_commit"], cost_table_sha256=pins["table_sha256"],
            cost_collection_repeated=False, simulation=False, ignore_eos=False,
            forced_budget_command_sent=False, requests=len(rows), max_output_tokens=512))
        private = private_runtime(output)
        write(output / "runtime-identity.json", runtime_identity(private, pins,
              require_managed_image=not args.preflight_only))
        from check_native import check
        table = output / "tables/equal-bin-bs1.json"
        write(output / "actual-native-load-check.json", check(private / "python/sglang", table))
        if args.preflight_only:
            print("CPU_PREFLIGHT_PASSED", json.dumps(dict(cost_cells_reused=432,
                  actual_requests=len(rows), cost_collection_repeated=False)), flush=True)
            return
        validate_actual(args, output, private, calibrator, table, report, rows,
                        expected_info=json.loads((output / "collection/server-info.json").read_text()))
        return
    write(output / "experiment.json", dict(schema_version=1, state="prepared_unmeasured",
        source_commit=subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        driver_sha256=sha(__file__), fitter_sha256=sha(HERE / "cost_table.py"),
        patch_sha256=sha(SOURCE / "patches/sglang/v41-hybrid-spark-38d9e4a3fe/hybrid-runtime.patch"),
        prompt_sha256=sha(args.prompts), calibrator_sha256=sha(calibrator),
        repeats=args.repeats, output_tokens=args.output_tokens, requested_m=list(range(1, 17)),
        allowed_uncommitted_overlap_tail_steps=1,
        expected_graph_grid=[6, 16], concurrency=1, tp=8, ep=8,
        simulated_cost_collection=True, cost_ignore_eos=True, actual_ignore_eos=False,
        real_acceptance_validation=True,
        numerical_equivalence_tested=False,
        samples=[{key: value for key, value in row.items() if key != "input_ids"} |
                 {"input_tokens": len(row["input_ids"])} for row in rows]))
    bootstrap = output / "bootstrap-NOT-MEASURED.json"
    write(bootstrap, dict(sample_batch_tokens=list(range(1, 17)), sample_steps_per_sec=[1.0] * 16,
                          max_batch_tokens=16))
    write(output / "bootstrap-provenance.json", dict(state="synthetic_not_measured",
        reason="multi-probe shape disables native uninitialized verify-all shortcut; every collection request uses a forced budget",
        path=bootstrap.name, sha256=sha(bootstrap)))
    private = private_runtime(output)
    from specforge.nsp.eval_config import ServingSpec
    ServingSpec(protocol="native", url="http://127.0.0.1:30000", model="deepseek-v4.1-flash",
                prompts=str(output / "measured-prompts.jsonl"), ignore_eos=True)
    if args.preflight_only:
        print("CPU_PREFLIGHT_PASSED", json.dumps(dict(requests=len(rows) * 16 * args.repeats,
              context_bins=sorted(selected), simulation="cost phase only")), flush=True)
        return
    collection = output / "collection"
    process, log = launch(args, collection, private, calibrator, bootstrap, simulation=True)
    try:
        update_state(receipt_path=output / "control-updates.jsonl", dspark_force_budget_frac=1.0)
        evaluate(args, collection, "warmup", [rows[0]], tokens=32, ignore_eos=True)
        for repeat in range(args.repeats):
            order = list(range(1, 17))
            if repeat % 2:
                order.reverse()
            ordered_rows = rows[repeat % len(rows):] + rows[:repeat % len(rows)]
            for m in order:
                frac = forced_fraction(m)
                if int(frac * 15) != m - 1:
                    raise ValueError("forced fraction failed integer budget conversion")
                update_state(receipt_path=output / "control-updates.jsonl",
                             dspark_force_budget_frac=frac, dspark_clear_info_records=True)
                receipts, payload = evaluate(args, collection, f"r{repeat}-m{m:02d}", ordered_rows,
                                              tokens=args.output_tokens, ignore_eos=True)
                cells = measured_cells(payload, receipts, ordered_rows, repeat=repeat, m=m)
                with (output / "cells.jsonl").open("a") as stream:
                    for cell in cells:
                        stream.write(json.dumps(cell) + "\n")
                print("COST_CELL_COMPLETE", json.dumps(dict(repeat=repeat, requested_m=m,
                    graph_tier=cells[0]["graph_tier"], context_bins=len(cells),
                    min_steady_steps=min(cell["steady_steps"] for cell in cells))), flush=True)
    finally:
        stop(process, log)
    report = fit(output)
    from check_native import check
    table = output / "tables/equal-bin-bs1.json"
    write(output / "native-load-check.json", check(private / "python/sglang", table))
    validate_actual(args, output, private, calibrator, table, report, rows,
                    expected_info=json.loads((collection / "server-info.json").read_text()))


if __name__ == "__main__":
    main()
