"""Offline regression for a successful log page followed by a transport timeout."""
import ast
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


class MonitorPageRecoveryTest(unittest.TestCase):
    def test_successful_page_survives_timeout_and_inclusive_retry(self):
        source = Path(__file__).with_name("denovo-ctx8k-r1-monitor-template.py")
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "drain_logs")
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(BASE=Path(directory), STARTS={"control": 100}, seen={"control": set()},
                combined={"control": []}, LOG_PAGE_LIMIT=2, os=os, time=time)
            first = {"Timestamp": "100", "Line": "prefix >> metadata"}
            boundary = {"Timestamp": "101", "Line": "prefix >> chunk-0"}
            final = {"Timestamp": "102", "Line": "prefix >> chunk-1"}
            calls = []

            def interrupted_api(action, job, query):
                calls.append(query["Start"])
                if len(calls) == 1:
                    return {"Data": {"Items": [first, boundary]}}
                raise subprocess.TimeoutExpired("mock GetLogs", 50)

            namespace["api"] = interrupted_api
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
            with self.assertRaises(subprocess.TimeoutExpired):
                namespace["drain_logs"]("control", "exact-existing-job")
            self.assertEqual(calls, [100, 101])
            self.assertEqual(namespace["STARTS"]["control"], 101)
            self.assertEqual(namespace["combined"]["control"], ["metadata", "chunk-0"])
            output = Path(directory, "denovo-ctx8k-r1-control-combined.log")
            self.assertEqual(output.read_text(), "metadata\nchunk-0\n")

            retry_calls = []

            def resumed_api(action, job, query):
                retry_calls.append(query["Start"])
                return {"Data": {"Items": [boundary, final] if len(retry_calls) == 1 else [final]}}

            namespace["api"] = resumed_api
            resumed = namespace["drain_logs"]("control", "exact-existing-job")
            self.assertEqual(retry_calls, [101, 102])
            self.assertEqual(resumed, [final])
            self.assertEqual(namespace["combined"]["control"], ["metadata", "chunk-0", "chunk-1"])
            self.assertEqual(output.read_text(), "metadata\nchunk-0\nchunk-1\n")
            self.assertEqual(len(namespace["seen"]["control"]), 3)


if __name__ == "__main__":
    unittest.main()
