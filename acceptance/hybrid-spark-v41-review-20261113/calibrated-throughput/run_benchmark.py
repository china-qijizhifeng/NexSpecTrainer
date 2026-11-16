"""Compare old/new Hybrid calibration and DSPARK on frozen DeNovoSWE prefixes."""
from __future__ import annotations

import argparse
from collections import Counter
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
sys.path.insert(0, str(PRIOR))
sys.path.insert(0, str(HERE.parent / "av-cost"))
import long_context_acceptance as context
from full_model_acceptance import nsp_run, sha, stop, write
from native_cycle_hook import DIRECTORY_ENV, load_cycles
from run_cost import fetch_info, info_payload, update_state, fresh_adaptive_evidence
from specforge.hybrid.config import HybridConfig
from specforge.hybrid.runtime_patch import apply_bundle

NEW_SHA = "f30e1653f277913c1cbecdbfff892551d13523a6bd3d705ada636c969fb799c4"
OLD_SHA = "0f481ca190c4312613fc191ffc94af292407b2f6c3e69f0a4a09bc8b2b8a7d09"
TABLE_SHA = "1d31c2432200e3d256f481333d6922ab92eb279fd332e591d3323dd0fb06c88c"
ORDER = ["dspark-1", "old-1", "new-1", "new-2", "dspark-2", "old-2",
         "old-3", "new-3", "dspark-3"]


def source_group(row):
    parts = row["provenance"]["instance_id"].split("__")
    assert len(parts) == 3 and all(parts)
    return "__".join(parts[1:])


def private_runtime(output):
    installed = Path(importlib.util.find_spec("sglang").origin).parent
    private = output / "runtime-benchmark"
    shutil.copytree(installed, private / "python/sglang", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(SOURCE / "specforge", private / "trainer/specforge",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    write(output / "patch.json", apply_bundle(private,
        SOURCE / "patches/sglang/v41-hybrid-spark-38d9e4a3fe", execute=True))
    # The existing observer reads CPU request fields and writes once per completed
    # request. Add a monotonic commit stamp; there is no CUDA event, wait or D2H.
    observer = private / "observer/native_cycle_hook.py"
    observer.parent.mkdir()
    text = (PRIOR / "native_cycle_hook.py").read_text()
    anchor = "committed_output_tokens=emitted, accepted_draft_tokens=accepted))"
    assert text.count(anchor) == 1
    text = text.replace("import os\n", "import os\nimport time\n", 1).replace(anchor,
        "committed_output_tokens=emitted, accepted_draft_tokens=accepted, "
        "committed_at_monotonic=time.monotonic()))", 1)
    compile(text, str(observer), "exec")
    observer.write_text(text)
    spec = importlib.util.spec_from_file_location("benchmark_observer", observer)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install(private / "python/sglang", output / "observer-install.json")
    return private


def launch(args, output, private, calibrator, table, variant, *, hybrid_overrides=None):
    try:
        requests.get("http://127.0.0.1:30000/server_info", timeout=2)
    except requests.ConnectionError:
        pass
    else:
        raise RuntimeError("dedicated benchmark port is occupied")
    output.mkdir()
    (output / "verify-cycles").mkdir()
    baseline = variant.startswith("dspark")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SGLANG_", "HYBRID_"))
           and key not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK")}
    env.update(SGLANG_RAGGED_VERIFY_MODE="static" if baseline else "compact",
               SGLANG_DSPARK_USE_GREEDY_DRAFT="1", SGLANG_JIT_DEEPGEMM_FAST_WARMUP="1",
               SGLANG_DSPARK_DEBUG_DUMP="core,step_cpu_time")
    env[DIRECTORY_ENV] = str(output / "verify-cycles")
    env["PYTHONPATH"] = os.pathsep.join([str(private / "observer"), str(private / "python"),
        str(private / "trainer"), str(PRIOR), env.get("PYTHONPATH", "")])
    command = context.server_command(args.model, "dspark" if baseline else "hybrid", 30000)
    command[command.index("--decode-log-interval") + 1] = "1000000"
    if not baseline:
        config = output / "hybrid-config.json"
        settings = dict(mode="extension", calibrator=str(calibrator), extra_budget_per_request=None,
            slot_price=0.0, draft_graph=True, fused_verify=True, compact_verify=True,
            fused_verify_io=True, lookahead_verify=False)
        settings.update(hybrid_overrides or {})
        HybridConfig(**settings).coefficients()
        write(config, settings)
        env["SGLANG_DSPARK_HYBRID_CONFIG"] = str(config)
        command += ["--speculative-dspark-sps-table-path", str(table)]
    write(output / "launch.json", dict(command=command, variant=variant,
        environment={key: value for key, value in env.items()
                     if key.startswith(("SGLANG_", "HYBRID_", "PYTHONPATH"))}))
    log = (output / "server.log").open("x")
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(output / "server-process.json", dict(pid=process.pid, fresh_process=True))
    started = time.monotonic()
    try:
        while time.monotonic() - started < 1800:
            if process.poll() is not None:
                raise RuntimeError(f"{variant} server exited {process.returncode}")
            try:
                info = fetch_info()
                payload = info_payload(info)
                assert payload["mode"] == ("static" if baseline else "compact")
                assert payload["verify_num_draft_tokens"] == (6 if baseline else 16)
                assert payload.get("simulate_acc_len") is None
                assert set(payload["components"]) == {"core", "step_cpu_time"}
                write(output / "server-info.json", info)
                write(output / "readiness.json", dict(seconds=time.monotonic() - started))
                if not baseline:
                    fresh_adaptive_evidence(private, output, process)
                print("SERVER_READY", variant, flush=True)
                return process, log
            except requests.RequestException:
                time.sleep(2)
        raise TimeoutError("benchmark server readiness")
    except BaseException:
        stop(process, log)
        raise


def evaluate(args, folder, variant, label, rows, *, tokens):
    phase = folder / label
    phase.mkdir()
    prompts = phase / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))
    baseline = variant.startswith("dspark")
    config = phase / "eval.json"
    write(config, dict(metrics=["al", "performance"], seed=42,
        serving=dict(protocol="native", url="http://127.0.0.1:30000", model="deepseek-v4.1-flash",
            checkpoint_field="model_path", prompts=str(prompts), temperature=0.0, top_p=1.0,
            max_new_tokens=tokens, ignore_eos=False, timeout=2400, concurrency=1, warmup_requests=0,
            expected_server_args=dict(model_path=str(args.model), random_seed=42,
                speculative_algorithm="DSPARK", speculative_num_draft_tokens=6 if baseline else 16,
                max_running_requests=1, disable_radix_cache=True, decode_log_interval=1000000))))
    base = [sys.executable, "-m", "specforge.nsp.cli", "--root", str(folder / "nsp")]
    status, result, attempt = nsp_run(base,
        ["eval", str(args.model), "-c", str(config), "--name", variant + "-" + label,
         "--request-id", variant + "-" + label], phase, "eval")
    receipts = [json.loads(line) for line in (attempt / "requests.jsonl").read_text().splitlines()]
    assert len(receipts) == len(rows)
    for row, prompt in zip(receipts, rows, strict=True):
        assert row["sample_id"] == prompt["id"] and row["input_ids"] == prompt["input_ids"]
        assert row["sampling"]["temperature"] == 0 and not row["sampling"].get("ignore_eos", False)
        assert row["meta_info"]["cached_tokens"] == row["meta_info"]["num_retractions"] == 0
        load_cycles(folder / "verify-cycles", row, 5 if baseline else 15)
    write(phase / "result.json", dict(run_id=status["id"], result=result,
        requests_file=str((attempt / "requests.jsonl").relative_to(args.output_dir))))
    print("THROUGHPUT_PASS_COMPLETE", variant, label, json.dumps(dict(
        requests=len(receipts), output_tokens=sum(row["completion_tokens"] for row in receipts),
        verify_cycles=sum(row["meta_info"]["spec_verify_ct"] for row in receipts))), flush=True)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prompts", "prompt-manifest", "old-calibrator", "new-calibrator", "sps-table", "model", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.output_dir = output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = context.load_frozen_prompts(args.model, args.prompts, args.prompt_manifest, output)
    assert len(rows) == 121
    frozen = {}
    for key, path, expected in (("old", args.old_calibrator, OLD_SHA),
                                ("new", args.new_calibrator, NEW_SHA)):
        assert sha(path) == expected
        artifact = json.loads(path.read_text())
        provenance = artifact["provenance"]
        assert provenance["target"] == sha(args.model / "config.json")
        assert provenance["tokenizer"] == sha(args.model / "tokenizer.json")
        assert provenance["temperature"] == 0
        destination = output / (key + "-calibrator.json")
        shutil.copy2(path, destination)
        HybridConfig(calibrator=str(destination)).coefficients()
        frozen[key] = destination
    assert sha(args.sps_table) == TABLE_SHA
    table = output / "measured-sps-bs1.json"
    shutil.copy2(args.sps_table, table)
    groups = {json.loads(group)[1] for group in json.loads(frozen["new"].read_text())["fit"]["validation_source_groups"]}
    heldout = [row["id"] for row in rows if source_group(row) in groups]
    assert len(groups) == 4 and len(heldout) == 29
    experiment = dict(source_commit=subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        old_calibrator_sha256=OLD_SHA, new_calibrator_sha256=NEW_SHA, table_sha256=TABLE_SHA,
        prompts_sha256=sha(args.prompts), server_order=ORDER, repeats=3,
        requests_per_pass=121, measured_requests=1089, max_new_tokens=512, ignore_eos=False,
        seed=42, request_seed="42 + request index; identical within each repeat across variants",
        concurrency=1, numerical_equivalence_tested=False, same_allocation=True,
        heldout_source_groups=sorted(groups), heldout_sample_ids=heldout,
        holdout_scope="fold0 excludes these four canonical sources; full validation includes eleven fitting sources",
        instrumentation="CPU commit deltas and monotonic stamps; native core,step_cpu_time only; no REQS D2H or CUDA events",
        decode_window="commit-to-commit intervals aligned to emitted tokens; first8/last2 committed cycles excluded",
        samples=[dict(id=row["id"], tokens=len(row["input_ids"]), source_group=source_group(row),
            bin=row["provenance"]["ctx_bin"], heldout=row["id"] in heldout) for row in rows])
    write(output / "experiment.json", experiment)
    private = private_runtime(output)
    for command in (["--help"], ["train", "--help"], ["eval", "--help"]):
        subprocess.run([sys.executable, "-m", "specforge.nsp.cli", *command],
                       check=True, stdout=subprocess.DEVNULL)
    if args.preflight_only:
        print("CPU_PREFLIGHT_PASSED", json.dumps(dict(requests=121, heldout=29, variants=ORDER)), flush=True)
        return
    completed = []
    write(output / "summary.json", dict(state="running", server_order=ORDER, completed=completed))
    for variant in ORDER:
        group, repeat = variant.split("-")
        ordered = list(reversed(rows)) if repeat == "2" else rows
        folder = output / variant
        calibrator = frozen.get(group)
        process, log = launch(args, folder, private, calibrator, table, variant)
        try:
            evaluate(args, folder, variant, "warmup", [rows[0], rows[-1]], tokens=32)
            update_state(receipt_path=folder / "control-updates.jsonl", dspark_clear_info_records=True)
            evaluate(args, folder, variant, "measured", ordered, tokens=512)
            payload = info_payload(fetch_info())
            assert payload.get("simulate_acc_len") is None
            write(folder / "measured/native-records.json", payload)
            if group != "dspark":
                assert payload["records"] and all("predicted_step_ms" in row and "predicted_theta" in row
                    for row in payload["records"])
            completed.append(variant)
            write(output / "summary.json", dict(state="running", server_order=ORDER, completed=completed))
        finally:
            stop(process, log)
    write(output / "summary.json", dict(state="completed", server_order=ORDER, completed=completed,
        numerical_equivalence_tested=False, same_allocation=True, measured_requests=1089))
    from analyze_benchmark import analyze
    analysis = analyze(output)
    write(output / "analysis.json", analysis)
    print("CALIBRATED_THROUGHPUT_COMPLETE", json.dumps(analysis["comparisons"]), flush=True)


if __name__ == "__main__":
    main()
