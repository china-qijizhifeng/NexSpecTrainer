"""Verify native control HTTP ACK/readback handling without GPU workloads."""

from __future__ import annotations

import argparse
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import requests

import run_cost
from cost_table import write


def validate():
    state = dict(ack=[True], records=[], status=200, raw=None, clear_on_command=False)
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            assert self.path == "/set_internal_state"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            # Match SetInternalStateReq's numeric Dict value schema: unlike
            # the downstream worker handler, the native HTTP layer rejects
            # null before dispatch. The previous fixture missed this split.
            if any(value is None for value in body["server_args"].values()):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"server_args values must be numeric; null rejected"}')
                return
            if state["clear_on_command"] and body["server_args"].get("dspark_clear_info_records"):
                state["records"] = []
            payload = state["raw"] if state["raw"] is not None else json.dumps(state["ack"])
            self.send_response(state["status"])
            self.end_headers()
            self.wfile.write(payload.encode())

        def do_GET(self):
            assert self.path == "/server_info"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(internal_states=[dict(dspark_info_record=dict(
                mode="compact", simulate_acc_len=None, records=state["records"]))])).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    post, get = requests.post, requests.get

    def url(original):
        return original.replace("http://127.0.0.1:30000", f"http://127.0.0.1:{server.server_port}")

    checks = []
    try:
        with patch.object(requests, "post", side_effect=lambda target, **kw: post(url(target), **kw)), \
             patch.object(requests, "get", side_effect=lambda target, **kw: get(url(target), **kw)):
            receipt = run_cost.update_state(dspark_force_budget_frac=1.0, dspark_clear_info_records=True)
            assert receipt["native_updated"] == [True]
            assert receipt["readback_record_count"] == 0
            assert seen[-1] == {"server_args": {"dspark_force_budget_frac": 1.0,
                                                "dspark_clear_info_records": True}}
            checks.append("native [true] response accepts exact worker keys and verifies clear by GET")
            state["ack"] = [True, True]
            run_cost.update_state(dspark_force_budget_frac=0.5)
            checks.append("per-rank [true,true] ACK accepts numeric forced budget")
            response = requests.post("http://127.0.0.1:30000/set_internal_state",
                json={"server_args": {"dspark_force_budget_frac": None}})
            assert response.status_code == 400
            before = len(seen)
            try:
                run_cost.update_state(dspark_force_budget_frac=None)
            except ValueError:
                assert len(seen) == before
                checks.append("native numeric HTTP schema rejects null; driver rejects reset before sending")
            else:
                raise AssertionError("null reset reached HTTP")
            for rejected in (False, True, [False], [], [True, False], [1], ["true"], {"updated": True}, [dict(error="rejected")]):
                state["ack"] = rejected
                try:
                    run_cost.update_state(dspark_force_budget_frac=0.5)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(f"invalid ACK accepted: {rejected!r}")
            checks.append("false, empty, scalar, mixed, numeric, string, dict and error ACKs rejected")
            state["ack"], state["records"] = [True], [dict(forward_ct=1)]
            try:
                run_cost.update_state(dspark_clear_info_records=True)
            except RuntimeError:
                checks.append("acknowledged clear with retained records rejected")
            else:
                raise AssertionError("uncleared records accepted")
            state["status"] = 400
            try:
                run_cost.update_state(dspark_force_budget_frac=0.5)
            except requests.HTTPError:
                checks.append("HTTP control failure rejected")
            else:
                raise AssertionError("HTTP400 accepted")
            state["status"], state["raw"] = 200, "not JSON"
            try:
                run_cost.update_state(dspark_force_budget_frac=0.5)
            except requests.exceptions.JSONDecodeError:
                checks.append("non-JSON control response rejected")
            else:
                raise AssertionError("invalid JSON accepted")
            state.update(ack=[True], records=[dict(forward_ct=123)], status=200, raw=None,
                         clear_on_command=True)
            with tempfile.TemporaryDirectory(prefix="hybrid-av-actual-control-") as temporary:
                output = Path(temporary)
                components = output / "runtime/python/sglang/srt/speculative/dspark_components"
                components.mkdir(parents=True)
                for file, cls, attr in (("dspark_worker_v2.py", "DSparkWorkerV2", "_forced_budget_frac"),
                                        ("dspark_planner.py", "HostConfidenceBudgetPlanner", "forced_budget_frac")):
                    (components / file).write_text(f"class {cls}:\n    def __init__(self):\n        self.{attr}: float | None = None\n")
                table = output / "table.json"
                table_value = dict(sample_batch_tokens=list(range(1, 17)),
                    sample_steps_per_sec=[100.0] * 6 + [80.0] * 10, max_batch_tokens=16)
                write(table, table_value)
                records = [dict(forward_ct=index, num_running_reqs=1,
                    budget=5 if index < 25 else 15, num_verify_tokens=6 if index < 25 else 16,
                    predicted_step_ms=10.0 if index < 25 else 12.5, predicted_theta=400.0,
                    step_cpu_ms=None if index == 0 else 10.0 if index < 25 else 12.5)
                    for index in range(50)]
                payload = dict(simulate_acc_len=None, records=records)
                receipts = [dict(completion_tokens=200, meta_info=dict(spec_verify_ct=50))]
                process = Namespace(pid=12345, poll=lambda: None)
                info = dict(version="fixture", internal_states=[])

                def launch(args, folder, private, calibrator, table, *, simulation):
                    assert simulation is False
                    folder.mkdir()
                    write(folder / "launch.json", dict(environment={}))
                    write(folder / "server-info.json", info)
                    return process, None

                def evaluate(args, folder, label, rows, **kwargs):
                    assert kwargs.get("ignore_eos", False) is False
                    return receipts, payload

                before = len(seen)
                with patch.object(run_cost, "launch", side_effect=launch), \
                     patch.object(run_cost, "evaluate", side_effect=evaluate), \
                     patch.object(run_cost, "stop"):
                    run_cost.validate_actual(Namespace(actual_only=True), output,
                        output / "runtime", output / "calibrator.json", table,
                        {"cells": 432}, [{"id": "fixture"}], expected_info=info)
                assert [request["server_args"] for request in seen[before:]] == [{"dspark_clear_info_records": True}]
                assert json.loads((output / "summary.json").read_text())["state"] == "completed"
                startup = json.loads((output / "actual-av/adaptive-startup.json").read_text())
                assert startup["native_initial_records"] == 1
                assert startup["process_exit_code"] is None
                assert startup["simulate_acc_len"] is None
                assert startup["simulation_environment"] == {}
                assert json.loads((output / "actual-av/fresh-server-info.json").read_text())["internal_states"][0]["dspark_info_record"]["records"]
                assert state["records"] == []
                checks.append("native startup records retained in diagnostics; nsp warmup then clear requires empty readback")
                checks.append("fresh actual-only orchestration completes with no force/reset POST; only clear has HTTP ACK/readback")
                write(output / "actual-av/launch.json", dict(environment={"SGLANG_SIMULATE_ACC_LEN": "1"}))
                try:
                    run_cost.fresh_adaptive_evidence(output / "runtime", output / "actual-av", process)
                except ValueError as error:
                    diagnostic = json.loads((output / "actual-av/adaptive-startup.json").read_text())
                    assert diagnostic["state"] == "rejected"
                    assert diagnostic["simulation_environment"] == {"SGLANG_SIMULATE_ACC_LEN": "1"}
                    assert "simulation_environment" in str(error)
                    checks.append("simulation still rejected with full diagnostics persisted before exception")
                else:
                    raise AssertionError("simulation environment accepted")
                constant = dict(payload, records=[dict(row, budget=5, num_verify_tokens=6,
                    predicted_step_ms=10.0) for row in records])
                try:
                    run_cost.validation_summary(constant, receipts, table_value)
                except ValueError:
                    checks.append("constant budget rejects actual AV validation even with valid table predictions")
                else:
                    raise AssertionError("constant budget accepted as adaptive")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    return dict(state="passed", fixture_only=True, gpu_workload=False, checks=checks,
        force_readback="native force fraction is a worker command, not a server arg; actual force validated by budget/M/tier records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate()
    write(args.output, result)
    print(json.dumps(dict(state=result["state"], checks=len(result["checks"]), fixture_only=True)))
