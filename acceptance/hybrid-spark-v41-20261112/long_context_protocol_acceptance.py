"""Exercise the 64K harness through real detached nsp Runs and local HTTP.

This is a transport fixture with synthetic model outputs. Inputs are either
synthetic or frozen, officially encoded DeNovoSWE prefixes. Real model
acceptance is performed separately on YiCloud.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading

import long_context_acceptance as acceptance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--encoding-snapshot", type=Path)
    args = parser.parse_args()
    if any((args.prompts, args.dataset_manifest, args.encoding_snapshot)) and not all((
            args.prompts, args.dataset_manifest, args.encoding_snapshot)):
        parser.error("frozen input validation requires prompts, dataset-manifest and encoding-snapshot")
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    model = folder / "fixture-checkpoint"
    model.mkdir()
    (model / "config.json").write_text("{}")
    def fake_encode(content, thinking):
        return [11] * (content.count(" reference") + len(content.replace(" reference", "").split()) + 9)
    prompts = (acceptance.load_frozen_prompts(args.encoding_snapshot, args.prompts,
        args.dataset_manifest, folder) if args.prompts
        else acceptance.prepare_prompts(model, folder, encode=fake_encode))
    lengths = sorted({len(row["input_ids"]) for row in prompts})
    count = len(prompts)
    prefill_ids = ({row["id"] for row in json.loads(args.dataset_manifest.read_text())["samples"]
                   if row["reference_next_tokens"][0] == 1} if args.prompts else set())
    if not args.prompts:
        assert count == 12 and lengths == [65535, 65536, 65537]
    seen = []
    current = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, payload):
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            assert self.path == "/get_server_info"
            self.respond(dict(server_args=current))

        def do_POST(self):
            assert self.path == "/generate"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert len(body["input_ids"]) in lengths
            assert body["sampling_params"]["max_new_tokens"] == acceptance.MAX_NEW_TOKENS
            assert body["sampling_params"]["temperature"] == 0
            assert "sampling_seed" in body["sampling_params"] and "seed" not in body["sampling_params"]
            seen.append(dict(rid=body["rid"], input_tokens=len(body["input_ids"]),
                             sampling=body["sampling_params"]))
            prefill_only = any(row["id"] in prefill_ids and row["input_ids"] == body["input_ids"]
                               for row in prompts)
            self.respond(dict(output_ids=[1] if prefill_only else [13, 14, 15, 1],
                meta_info=dict(completion_tokens=1 if prefill_only else 4,
                               spec_verify_ct=0 if prefill_only else 1, spec_num_correct_drafts=0)))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = [sys.executable, "-m", "specforge.nsp.cli", "--root", str(folder / "nsp")]
    run_receipts = {}
    try:
        for variant in ("target", "dspark", "hybrid"):
            current.clear()
            current.update(model_path=str(model), random_seed=42, context_length=acceptance.CONTEXT_LENGTH,
                chunked_prefill_size=acceptance.PREFILL_CHUNK, max_running_requests=1,
                speculative_algorithm=None if variant == "target" else "DSPARK",
                speculative_draft_model_path=None if variant == "target" else str(model),
                speculative_num_draft_tokens=16 if variant == "hybrid" else 6)
            destination = folder / variant
            destination.mkdir()
            status, result, attempt = acceptance.evaluate(base, model, variant, destination,
                folder / "measured-prompts.jsonl", server.server_port)
            rows = list(map(json.loads, (attempt / "requests.jsonl").read_text().splitlines()))
            assert len(rows) == result["stages"]["serving"]["request_count"] == count
            assert {row["sample_id"]: row["input_ids"] for row in rows} == {row["id"]: row["input_ids"] for row in prompts}
            zero_rows = [row for row in rows if row["sample_id"] in prefill_ids]
            for row in zero_rows:
                observed = acceptance.load_cycles(folder / "fixture-no-decode", row, 15)
                assert observed["cycles"] == [] and observed["prefill_tokens"] == 1
            stage = result["stages"]["serving"]
            assert stage["performance"]["completion_tokens"] == 4 * (count - len(prefill_ids)) + len(prefill_ids)
            if variant != "target":
                assert stage["overall"]["al"] == dict(value=4.0,
                    numerator=4.0 * (count - len(prefill_ids)), denominator=float(count - len(prefill_ids)))
                assert stage["al_population"]["prefill_only_requests"] == len(prefill_ids)
            run_receipts[variant] = dict(id=status["id"], state=status["state"], measured_requests=len(rows),
                                        prefill_only_requests=len(zero_rows))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(seen) == 3 * (count + 1)
    first_ctx = len(prompts[0]["input_ids"]) + 1
    observed = [dict(sample_id=prompts[0]["id"], prefill_tokens=1, cycles=[
        dict(cycle_id=0, ctx_len=first_ctx, committed_output_tokens=16),
        dict(cycle_id=1, ctx_len=first_ctx + 16, committed_output_tokens=4)])]
    summary = acceptance.summarize_cycles(observed, prompts)
    assert len(summary["long_commits_followed_by_decode"]) == 1
    observed[0]["cycles"][1]["ctx_len"] -= 1
    try:
        acceptance.summarize_cycles(observed, prompts)
    except ValueError:
        rejected = True
    else:
        raise AssertionError("corrupted 64K context advancement was accepted")
    receipt = dict(passed=True, scope=__doc__, nsp_runs=run_receipts, total_http_requests=len(seen),
        measured_per_variant=count, warmup_per_variant=1, input_lengths=lengths,
        prompts_sha256=acceptance.sha(folder / "measured-prompts.jsonl"),
        input_source="frozen DeNovoSWE validation" if args.prompts else "synthetic encoding fixture",
        prefill_only_requests_per_variant=len(prefill_ids),
        max_input_output_tokens=max(lengths) + acceptance.MAX_NEW_TOKENS,
        server_context_length=acceptance.CONTEXT_LENGTH, corrupt_context_rejected=rejected)
    acceptance.write(folder / "summary.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
