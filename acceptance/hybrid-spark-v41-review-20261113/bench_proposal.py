"""Measure cached proposal submission before model loading on the managed GPU run."""
import json
from pathlib import Path
from types import SimpleNamespace
import statistics
import time

import torch

from specforge.hybrid.config import HybridConfig
from specforge.hybrid.sglang_runtime import HybridDraftGraph, HybridRuntime


def time_calls(function, iterations=500):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    started = time.perf_counter()
    start.record()
    for _ in range(iterations):
        function()
    stop.record()
    stop.synchronize()
    return dict(stream_ms_per_call=start.elapsed_time(stop) / iterations,
                wall_ms_per_call=1000 * (time.perf_counter() - started) / iterations)


@torch.inference_mode()
def run(output):
    runtime = HybridRuntime(HybridConfig(mode='extension', uncalibrated_acceptance=0.9,
        extra_budget_per_request=15, compact_verify=True, fused_verify=True, lookahead_verify=True),
        'cuda', 'unused')
    runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((3, 70000), device='cuda', dtype=torch.int32)))
    runtime.epilogue = SimpleNamespace(draft_tokens_buf=torch.empty(15, device='cuda', dtype=torch.int64))
    inputs = (torch.tensor([1], device='cuda', dtype=torch.int64),
        torch.tensor([65536], device='cuda', dtype=torch.int32),
        torch.tensor([[42]], device='cuda', dtype=torch.int64),
        torch.arange(7, 12, device='cuda', dtype=torch.int64).reshape(1, 5),
        torch.full((1, 5), 0.8, device='cuda', dtype=torch.float32))
    runtime._ngram_cache[1, :15] = torch.arange(7, 22, device='cuda')
    runtime._ngram_cache[1, 15:] = torch.tensor([15, 15, 1, 32], device='cuda')
    graph = HybridDraftGraph(runtime, inputs, cached_ngram=True)

    def old():
        selected, _, _ = graph.replay(inputs, 0.0, 15)
        runtime.epilogue.draft_tokens_buf.copy_(selected.tokens.reshape(-1))

    def fused():
        return runtime._cached_extension(inputs)

    smoke = []
    for name, count, first in (('long_extension', 15, 7), ('short_match', 5, 7),
                               ('no_match', 0, 7), ('different_prefix', 15, 99)):
        runtime._ngram_cache[1, 15] = count
        runtime._ngram_cache[1, 0] = first
        selected, ids, layout = fused()
        torch.cuda.synchronize()
        length, source, verify_len = selected.lengths.item(), selected.source.item(), layout.verify_lens.item()
        assert length in (5, 15) and source in (0, 2) and 1 <= verify_len <= length + 1
        assert torch.isfinite(selected.survival).all().item() and ids.shape == (1, 16)
        smoke.append(dict(case=name, selected_length=length, source=source, verify_len=verify_len))
    runtime._ngram_cache[1, 15] = 15
    runtime._ngram_cache[1, 0] = 7
    for _ in range(50):
        old()
        fused()
    timings = {name: [] for name in ('cached_graph', 'fused_kernel')}
    for order in (('cached_graph', 'fused_kernel'), ('fused_kernel', 'cached_graph')) * 2:
        for name in order:
            timings[name].append(time_calls(old if name == 'cached_graph' else fused))
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
        scope='cached batch-one extension proposal only; excludes model, scan, TP and HTTP; no numerical differential',
        structural_smoke=smoke, timings=timings,
        median_ms={name: statistics.median(row['stream_ms_per_call'] for row in values)
                   for name, values in timings.items()})
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print('PROPOSAL_BENCH_COMPLETE', json.dumps(result), flush=True)
    return result
