"""Read a measured SPS table with the native loader and exact planner functions.

Only the CPU planning definitions are compiled from the pinned native source;
the CUDA runtime is not imported or stubbed. This checks real JSON/lookup and
budget semantics without treating it as a serving performance acceptance.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Optional, Union

import msgspec
import torch


def check(sglang_root, table_path):
    components = Path(sglang_root) / "srt/speculative/dspark_components"
    sps_path = components / "dspark_sps.py"
    spec = importlib.util.spec_from_file_location("_av_cost_native_sps", sps_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    table = module.load_sps_table_from_path(str(table_path))
    if module.is_uninitialized_sps_table(table):
        raise ValueError("native loader classified the table as uninitialized")
    if not isinstance(table, module.SpsCostTable) or table.sample_batch_tokens != list(range(1, 17)):
        raise ValueError("expected all sixteen measured batch-one requested-M probes")
    namespace = dict(msgspec=msgspec, torch=torch, Optional=Optional, Union=Union,
        SpsCostTable=module.SpsCostTable, SpsAdditiveCostTable=module.SpsAdditiveCostTable,
        _interp_clamped=module._interp_clamped)
    names = {"DSparkScheduleConfig", "VerifyBudgetDecision", "compute_verify_token_budget",
             "_lookup_sps_tensor", "_additive_step_time_tensor"}
    planner_path = components / "dspark_planner.py"
    source = planner_path.read_text()
    nodes = [node for node in ast.parse(source).body if getattr(node, "name", None) in names]
    if {node.name for node in nodes} != names:
        raise ValueError("the pinned native planner contract changed")
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(planner_path), "exec"), namespace)
    config = namespace["DSparkScheduleConfig"](gamma=15)
    probes = {"zero": [0.0] * 15, "shallow": [0.9] * 5 + [0.001] * 10,
              "deep": [0.99] * 15}
    decisions = {}
    for name, survival in probes.items():
        decision = namespace["compute_verify_token_budget"](
            history_survival_probs=torch.tensor([survival], dtype=torch.float32),
            sps_table=table, cfg=config)
        decisions[name] = msgspec.to_builtins(decision)
    if decisions["zero"]["budget"] != 0 or decisions["deep"]["budget"] <= decisions["zero"]["budget"]:
        raise ValueError("native planner did not change its budget across CPU probes")
    times = [1 / table.lookup(m) for m in range(1, 17)]
    if not all(torch.isfinite(torch.tensor(times))) or min(times) <= 0:
        raise ValueError("native lookup returned invalid costs")
    if max(times) <= min(times):
        raise ValueError("all measured costs became flat after fitting")
    return dict(loader="native load_sps_table_from_path", initialized=True,
        probes=16, scope="CPU loader/lookup and exact native planner functions; not serving",
        step_seconds=times, decisions=decisions,
        table_sha256=hashlib.sha256(Path(table_path).read_bytes()).hexdigest(),
        sps_source_sha256=hashlib.sha256(sps_path.read_bytes()).hexdigest(),
        planner_source_sha256=hashlib.sha256(planner_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check(args.sglang_root, args.table)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered)
