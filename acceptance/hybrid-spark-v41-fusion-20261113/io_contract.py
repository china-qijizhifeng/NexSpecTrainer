"""Differential check of the real pinned pack/scatter methods and graph replay."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from specforge.hybrid.verify_io import CompactVerifyIO

HERE = Path(__file__).resolve().parent


class Struct(SimpleNamespace):
    def __init_subclass__(cls, **_):
        pass


def native(root, device):
    if device == 'cuda':
        import triton
        import triton.language as tl
    else:
        triton = SimpleNamespace(jit=lambda f=None, **_: f if f else lambda g: g)
        tl = SimpleNamespace()
    scope = dict(torch=torch, triton=triton, tl=tl, msgspec=SimpleNamespace(Struct=Struct),
                 _SEARCH_NBITS=11, _is_cpu=False, _is_npu=False, _is_hip=False,
                 _is_musa=False, _is_xpu=False, _is_cuda=device == 'cuda',
                 _get_oot_speculative_cache_locs_fn=lambda: None,
                 next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
                 inputs_on_cuda=lambda **_: device == 'cuda')
    compiled = ModuleType('hybrid_verify_io_contract_native_' + device)
    compiled.__dict__.update(scope)
    sys.modules[compiled.__name__] = compiled
    scope = compiled.__dict__
    paths = [root / 'python/sglang/kernels/ops/speculative/cache_locs.py',
             root / 'python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py']
    for path in paths:
        tree = ast.parse(path.read_text())
        body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        if path.name == 'cache_locs.py':
            # This differential harness executes the pinned CUDA cache gather,
            # without invoking the unrelated out-of-tree platform import hook.
            body = [n for n in body if n.name in ('assign_extend_cache_locs', 'assign_extend_cache_locs_func')]
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *body], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), scope)
    assert scope['_get_oot_speculative_cache_locs_fn']() is None
    if device != 'cuda':
        def cache_oracle(**kw):
            table = kw['req_to_token']
            result = table.new_empty(kw['batch_size'] * kw['draft_token_num'], dtype=torch.int64)
            offset = 0
            for slot, begin, end in zip(kw['req_pool_indices'], kw['start_offset'], kw['end_offset']):
                size = int(end - begin)
                result[offset:offset + size] = table[int(slot), int(begin):int(end)]
                offset += size
            return result
        scope['assign_extend_cache_locs_func'] = cache_oracle
    module = ModuleType('sglang.kernels.ops.speculative.dspark.dspark_verify_window')
    module.RaggedVerifyWindow = scope['RaggedVerifyWindow']
    return scope, module, paths


def layout(counts, tier, device, host=True):
    lens = torch.tensor(counts, dtype=torch.int32, device=device)
    ptr = torch.cat((lens.new_zeros(1), lens.cumsum(0).to(torch.int32)))
    return SimpleNamespace(verify_lens=lens, qo_indptr_device=ptr,
        graph_num_tokens=tier, verify_lens_cpu=counts if host else None)


def bitwise(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), 'data movement changed bits'


def sample(counts, tier, device):
    bs = len(counts)
    table = torch.arange((bs + 3) * 69664, dtype=torch.int64, device=device).reshape(bs + 3, -1)
    batch = SimpleNamespace(seq_lens=torch.tensor([65536 - i * 8191 for i in range(bs)], device=device),
        req_pool_indices=torch.arange(bs, 0, -1, dtype=torch.int32, device=device))
    # The native CUDA gather flattens anchors with gamma=draft_tokens.shape[1],
    # whereas its CPU oracle indexes [:, 0]. Supply that native width while
    # retaining non-contiguous storage to exercise our explicit input strides.
    anchors = (torch.arange(bs * 30, device=device).reshape(bs, 30) + 31)[:, ::2]
    drafts = (torch.arange(bs * 30, device=device).reshape(bs, 30) + 117)[:, ::2]
    runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=table))
    return dict(batch=batch, layout=layout(counts, tier, device), draft_block_ids=anchors,
                draft_tokens=drafts, bs=bs, device=device, verify_num_draft_tokens=16, model_runner=runner)


def check(root, device):
    scope, module, paths = native(root, device)
    prepare = scope['BuildRaggedVerifyWindow'].execute
    scatter = scope['ScatterCompactToStrided'].execute
    fusion = CompactVerifyIO(16)
    scenarios = [([n], 16 if n > 6 else 6) for n in range(1, 17)]
    scenarios += [([16, 1], 32), ([1, 16], 32), ([6, 0, 16, 1], 32),
                  ([0, 1, 0, 6], 16), ([6, 6, 6], 64), ([16, 16, 16], 64)]
    count = 0
    with patch.dict(sys.modules, {module.__name__: module}):
        for counts, tier in scenarios:
            kw = sample(counts, tier, device)
            expected, actual = prepare(**kw), fusion.prepare(**kw)
            for field in ('positions', 'verify_cache_loc', 'verify_ids', 'window_index'):
                try:
                    bitwise(getattr(expected, field), getattr(actual, field))
                except AssertionError as error:
                    raise AssertionError(dict(counts=counts, tier=tier, field=field,
                        expected=getattr(expected, field).tolist(), actual=getattr(actual, field).tolist())) from error
            for dtype in (torch.float32, torch.bfloat16):
                logits = torch.randn((tier, 1030), device=device, dtype=dtype)[:, ::2]
                hidden = torch.randn((tier, 1542), device=device, dtype=dtype)[:, ::2]
                # Include exact NaN/-0 copies; numerical allclose would hide these.
                logits[0, :4] = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.0], device=device, dtype=dtype)
                outs = fusion.scatter(compact_logits=logits, compact_hidden=hidden, layout=kw['layout'])
                for inp, out in zip((logits, hidden), outs):
                    oracle = scatter(compact=inp, layout=kw['layout'], fill_value=0.0, verify_num_draft_tokens=16)
                    bitwise(oracle, out)
            count += 1
        graph_count = 0
        if device == 'cuda':
            kw = sample([6, 16, 6, 16], 64, device)
            kw['layout'].verify_lens_cpu = None
            logits = torch.randn((64, 515), device=device)
            hidden = torch.randn((64, 771), device=device, dtype=torch.bfloat16)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fusion.prepare(**kw)
                    fusion.scatter(compact_logits=logits, compact_hidden=hidden, layout=kw['layout'])
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                packed = fusion.prepare(**kw)
                outputs = fusion.scatter(compact_logits=logits, compact_hidden=hidden, layout=kw['layout'])
            torch.cuda.current_stream().wait_stream(stream)
            for counts in ([16, 6, 16, 6], [1, 1, 1, 1], [0, 6, 0, 16], [16] * 4, [6] * 4):
                live = layout(counts, 64, device)
                kw['layout'].verify_lens.copy_(live.verify_lens)
                kw['layout'].qo_indptr_device.copy_(live.qo_indptr_device)
                kw['batch'].seq_lens.add_(1)
                kw['batch'].req_pool_indices.copy_(torch.roll(kw['batch'].req_pool_indices, 1))
                kw['draft_tokens'].add_(3)
                kw['draft_block_ids'].add_(7)
                logits.add_(0.25)
                hidden.add_(0.5)
                graph.replay()
                expected = prepare(**kw)
                for field in ('positions', 'verify_cache_loc', 'verify_ids', 'window_index'):
                    bitwise(getattr(expected, field), getattr(packed, field))
                for inp, out in zip((logits, hidden), outputs):
                    bitwise(scatter(compact=inp, layout=kw['layout'], fill_value=0.0, verify_num_draft_tokens=16), out)
                graph_count += 1
    return dict(bitwise_cases=count, graph_replays=graph_count, device=device,
        source={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def timing(fn, graph=False):
    for _ in range(5):
        fn()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            fn()
        fn = capture.replay
    torch.cuda.synchronize()
    cpu, gpu = [], []
    for _ in range(21):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        began = time.perf_counter()
        for _ in range(20):
            fn()
        elapsed = (time.perf_counter() - began) * 1000 / 20
        end.record()
        end.synchronize()
        cpu.append(elapsed)
        gpu.append(start.elapsed_time(end) / 20)
    return dict(cpu_median_ms=statistics.median(cpu), stream_median_ms=statistics.median(gpu),
                stream_p90_ms=sorted(gpu)[18], iterations=420, graph=graph)


def benchmark(root, vocab, hidden_size):
    scope, module, _ = native(root, 'cuda')
    results = []
    with patch.dict(sys.modules, {module.__name__: module}):
        for counts, tier in (([6], 6), ([16], 16), ([6, 16, 6, 16], 64)):
            kw = sample(counts, tier, 'cuda')
            fusion = CompactVerifyIO(16)
            logits = torch.randn((tier, vocab), device='cuda')
            hidden = torch.randn((tier, hidden_size), device='cuda', dtype=torch.bfloat16)
            def old_pack():
                return scope['BuildRaggedVerifyWindow'].execute(**kw)
            def new_pack():
                return fusion.prepare(**kw)
            def old_scatter():
                return [scope['ScatterCompactToStrided'].execute(compact=x, layout=kw['layout'], fill_value=0.0,
                                                               verify_num_draft_tokens=16) for x in (logits, hidden)]
            def new_scatter():
                return fusion.scatter(compact_logits=logits, compact_hidden=hidden, layout=kw['layout'])
            row = dict(counts=counts, tier=tier, vocab=vocab, hidden_size=hidden_size)
            for name, fn in (('old_pack', old_pack), ('fused_pack', new_pack),
                             ('old_scatter', old_scatter), ('fused_scatter', new_scatter)):
                row[name] = timing(fn)
                row[name + '_graph'] = timing(fn, graph=True)
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sglang-root', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    result = check(args.sglang_root, args.device)
    if args.benchmark:
        config = json.loads((args.model / 'config.json').read_text())
        text = config.get('text_config', config)
        result['benchmark'] = benchmark(args.sglang_root,
            text.get('padded_vocab_size') or text['vocab_size'], text['hidden_size'])
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
