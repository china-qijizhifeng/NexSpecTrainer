"""Exercise the pinned native Engram methods without importing the model stack.

The fixed-width native forward is the oracle. On CUDA the same extracted forward
calls the real Triton helper, including repeated graph replay with changing caps,
slots and history. No tokenizer, model weights or emulated hashing is involved.
"""
from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def extract(path, class_name, methods, globals_):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert {n.name for n in body} == set(methods)
    new_cls = ast.ClassDef(name=class_name, bases=[], keywords=[], body=body, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), new_cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), globals_)
    return globals_[class_name]


def load_hasher(root, device):
    path = root / "python/sglang/srt/layers/engram.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_engram_hash_ids")
    scope = dict(torch=torch, MODE_DECODE=0, MODE_VERIFY=1, MODE_EXTEND=2,
                 MM_PAD_SHIFT_VALUE=1000, _cuda_kernels=lambda t: t.is_cuda)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    if device == "cuda":
        helper = root / "python/sglang/kernels/ops/embeddings/engram_hash.py"
        spec = importlib.util.spec_from_file_location("compact_native_engram_hash", helper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("engram_hash_ids", "engram_hash_ids_and_commit", "engram_hash_extend_and_commit", "engram_commit_history"):
            scope[name] = getattr(module, name)
    cls = extract(path, "EngramHasher", ("forward", "new_hash_ids", "_torch_hash_ids", "hash_windows", "commit_after_verify"), scope)
    obj = cls()
    obj.max_ngram_size, obj.pad_id, obj.pad_row = 4, 0, 8
    obj.image_token_id, obj._cpu_hash_params = 96, None
    obj.token_map = torch.arange(97, dtype=torch.int64, device=device)
    obj.multipliers = torch.tensor([[3, 5, 7, 11], [13, 17, 19, 23]], device=device)
    obj.primes = torch.tensor([[[101, 103], [107, 109], [113, 127]], [[131, 137], [139, 149], [151, 157]]], device=device)
    sizes = obj.primes.flatten(1)
    obj.offsets = torch.cat((torch.zeros((2, 1), dtype=torch.int64, device=device), sizes.cumsum(1)[:, :-1]), dim=1)
    obj.history = torch.zeros((9, 3), dtype=torch.int32, device=device)
    return obj


def layout(lens, tier, device):
    lens = torch.tensor(lens, dtype=torch.int32, device=device)
    ptr = torch.cat((lens.new_zeros(1), lens.cumsum(0).to(torch.int32)))
    return SimpleNamespace(verify_lens=lens, qo_indptr_device=ptr,
                           extend_start_loc=ptr[:-1].clone(), graph_num_tokens=tier,
                           total_verify_tokens=sum(lens.cpu().tolist()), bs=len(lens), cap=16)


MODE = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True,
                       is_extend=lambda: True, is_idle=lambda: False)


def batch(slots, positions, ragged):
    return SimpleNamespace(forward_mode=MODE, req_pool_indices=slots, positions=positions,
                           spec_info=SimpleNamespace(draft_token_num=16),
                           ragged_verify_layout=ragged, out_cache_loc=None)


def check_staging(root, device):
    cls = extract(root / "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py",
                  "DecodeCudaGraphRunner", ("_stage_ragged_verify_layout",), {})
    runner = cls()
    captured = layout([16, 16, 0, 0], 32, device)
    runner._captured_ragged_layouts = {32: captured}
    runner.captured_req_width = 16
    for lens in ([6, 16, 0, 0], [16, 6, 0, 0], [1, 6, 16, 0], [6, 6, 6, 6]):
        live = layout(lens, 32, device)
        runner._stage_ragged_verify_layout(live, 32)
        assert torch.equal(captured.extend_start_loc, live.qo_indptr_device[:-1]), "stale graph request starts"
        assert torch.equal(captured.qo_indptr_device, live.qo_indptr_device)
    return 4


def check_admission(root):
    path = root / "python/sglang/srt/speculative/ragged_verify.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_target_verify_graph_key")
    scope = {}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    key = scope["compute_target_verify_graph_key"]
    for bs, total, tier in ((1, 6, 6), (3, 48, 64), (3, 28, 32)):
        assert key(bs=bs, num_draft_tokens=16,
                   ragged_layout=SimpleNamespace(graph_num_tokens=tier, total_verify_tokens=total)) == (tier, tier)
    for total, tier in ((49, 64), (48, 32)):
        try:
            key(bs=3, num_draft_tokens=16,
                ragged_layout=SimpleNamespace(graph_num_tokens=tier, total_verify_tokens=total))
        except AssertionError:
            pass
        else:
            raise AssertionError("invalid real-token capacity admitted")
    return 5


def check_sparse_requests(root, device):
    path = root / "python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "token_req_indices")
    scope = dict(torch=torch)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    indices = scope['token_req_indices']
    slots = torch.tensor([7, 2, 5, 1], dtype=torch.int32, device=device)
    live = layout([6, 16, 0, 0], 32, device)
    cache = torch.zeros(32, dtype=torch.int64, device=device)
    fb = batch(slots, cache.clone(), live)
    fb.out_cache_loc = cache
    cases = ([6, 16, 0, 0], [16, 6, 0, 0], [1, 0, 6, 0], [16, 16, 0, 0])
    for lens in cases:
        fresh = layout(lens, 32, device)
        live.qo_indptr_device.copy_(fresh.qo_indptr_device)
        cache.zero_()
        cache[:sum(lens)] = 1
        expected = [int(slots[r]) for r, count in enumerate(lens) for _ in range(count)]
        expected += [0] * (32 - len(expected))
        assert indices(fb, num_tokens=32).tolist() == expected
    # A full-coverage attention layout can assign trailing padding to the last
    # real request. Cache locations still identify invalid tokens unambiguously.
    live.qo_indptr_device.copy_(layout([16, 16, 0, 0], 32, device).qo_indptr_device)
    cache.zero_()
    cache[:6] = 1
    assert indices(fb, num_tokens=32).tolist() == [7] * 6 + [0] * 26
    if device == 'cuda':
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                indices(fb, num_tokens=32)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = indices(fb, num_tokens=32)
        torch.cuda.current_stream().wait_stream(stream)
        for lens in cases:
            live.qo_indptr_device.copy_(layout(lens, 32, device).qo_indptr_device)
            slots.copy_(torch.roll(slots, 1))
            cache.zero_()
            cache[:sum(lens)] = 1
            graph.replay()
            expected = [int(slots[r]) for r, count in enumerate(lens) for _ in range(count)]
            assert out.tolist() == expected + [0] * (32 - len(expected))
    return 5 + (4 if device == 'cuda' else 0)


def check_sparse_metadata(root, device):
    """Check real metadata-constructor wiring; expansion/allocator are facades."""
    scope = dict(torch=torch, functools=functools,
                 create_paged_compressor_data=lambda **_: None,
                 DSV4Metadata=lambda core, indexer, **kw: SimpleNamespace(**kw))
    cls = extract(root / 'python/sglang/srt/layers/attention/deepseek_v4_backend.py',
                  'DeepseekV4AttnBackend', ('make_forward_metadata_from_raw_verify',), scope)
    backend = cls()
    backend.speculative_num_draft_tokens = 16
    backend.MAX_SEQ_LEN_FOR_CAPTURE = 69632
    backend.has_c4 = backend.has_c128 = False
    backend.token_to_kv_pool = backend.req_to_token = None
    backend.init_forward_metadata_indexer = lambda *_args, **_kw: None
    for lens in ([6, 16], [16, 6], [1, 1]):
        slots = torch.tensor([7, 2], dtype=torch.int32, device=device)
        req = torch.tensor([int(slots[r]) for r, n in enumerate(lens) for _ in range(n)] +
                           [2] * (32 - sum(lens)), device=device)
        pos = torch.arange(32, dtype=torch.int64, device=device) + 65536
        out_loc = torch.zeros(32, dtype=torch.int64, device=device)
        out_loc[:sum(lens)] = 1
        core = SimpleNamespace(low_ratios=[1, 2], positions_casual=pos)
        backend._expand_prefill_casually_vectorized = lambda **_: (pos + 1, req)
        backend.make_core_attn_metadata = lambda **_: core
        raw = SimpleNamespace(req_pool_indices=slots, seq_lens=torch.tensor([65536, 4096], device=device),
            out_cache_loc=out_loc, extend_seq_lens=torch.tensor(lens, device=device),
            verify_lens=torch.tensor(lens, device=device), total_verify_tokens=32,
            extend_start_loc=None, c128_compress_metadata=None)
        metadata = backend.make_forward_metadata_from_raw_verify(raw)
        expected = req.clone()
        expected[sum(lens):] = 0
        assert torch.equal(metadata.low_ratio_req_indices, expected)
        assert torch.equal(metadata.low_ratio_pos_i64, pos)
    return 3


def check_forward(root, device):
    hasher = load_hasher(root, device)
    generator = torch.Generator().manual_seed(314159)
    checks = 0
    for lens in ([6], [16], [1], [6, 16, 1, 6], [16, 6, 16, 1], [1, 0, 6, 0], [6, 16, 0, 0]):
        bs = len(lens)
        for base_position in (0, 65536):
            slots = torch.tensor([7, 2, 5, 1][:bs], dtype=torch.int32, device=device)
            ids = torch.randint(1, 90, (bs, 16), generator=generator).to(device)
            # Exercise both scheduler multimodal pads and direct image tokens.
            ids[:, 2], ids[:, 4] = 1007, 96
            positions = torch.arange(16, device=device).expand(bs, -1) + base_position
            history = torch.randint(1, 90, (9, 3), dtype=torch.int32, generator=generator).to(device)
            hasher.history.copy_(history)
            oracle = hasher.forward(ids.flatten(), batch(slots, positions.flatten(), None)).reshape(bs, 16, 2, 6)
            valid = sum(lens)
            tier = max(valid + 3, bs * 6)
            live = layout(lens, tier, device)
            packed = torch.zeros(tier, dtype=ids.dtype, device=device)
            packed_pos = torch.zeros(tier, dtype=positions.dtype, device=device)
            cursor = 0
            for r, count in enumerate(lens):
                packed[cursor:cursor + count] = ids[r, :count]
                packed_pos[cursor:cursor + count] = positions[r, :count]
                cursor += count
            result = hasher.forward(packed, batch(slots, packed_pos, live))
            expected = torch.cat([oracle[r, :count] for r, count in enumerate(lens)])
            assert torch.equal(result[:valid], expected), (lens, base_position, "hash mismatch")
            assert torch.equal(hasher.history, history), "verify mutated history"
            # The native acceptance commit must consume strided original inputs.
            live_rows = [r for r, count in enumerate(lens) if count]
            commits = torch.tensor([max(1, lens[r] - 1) for r in live_rows], dtype=torch.int32, device=device)
            hasher.commit_after_verify(ids[live_rows], slots[live_rows], commits)
            expected_history = history.clone()
            for r, count in zip(live_rows, commits.cpu().tolist(), strict=True):
                expected_history[slots[r]] = torch.cat((history[slots[r]], ids[r].to(torch.int32))) [count:count + 3]
            assert torch.equal(hasher.history, expected_history), "accepted-input history mismatch"
            checks += 1
    return checks


def check_graph(root):
    hasher = load_hasher(root, "cuda")
    tier, bs = 32, 4
    live = layout([6, 16, 0, 0], tier, "cuda")
    slots = torch.tensor([7, 2, 5, 1], dtype=torch.int32, device="cuda")
    ids = torch.zeros(tier, dtype=torch.int64, device="cuda")
    positions = ids.clone()
    fb = batch(slots, positions, live)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            hasher.forward(ids, fb)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = hasher.forward(ids, fb)
    torch.cuda.current_stream().wait_stream(stream)
    generator = torch.Generator().manual_seed(2718)
    cpu = load_hasher(root, "cpu")
    cases = ([6, 16, 0, 0], [16, 6, 0, 0], [1, 6, 16, 0], [6, 6, 6, 6], [1, 0, 6, 0])
    for step in range(30):
        lens = cases[step % len(cases)]
        fresh = layout(lens, tier, "cuda")
        # Host capture totals are deliberately stale. Replay must read device nnz.
        live.verify_lens.copy_(fresh.verify_lens)
        live.qo_indptr_device.copy_(fresh.qo_indptr_device)
        live.extend_start_loc.copy_(fresh.extend_start_loc)
        slots.copy_(torch.roll(slots, 1))
        history = torch.randint(1, 90, (9, 3), dtype=torch.int32, generator=generator)
        tokens = torch.randint(1, 90, (bs, 16), generator=generator)
        pos = torch.arange(16).expand(bs, -1) + step * 8192
        cpu.history.copy_(history)
        expected = cpu.forward(tokens.flatten(), batch(slots.cpu(), pos.flatten(), None)).reshape(bs, 16, 2, 6)
        hasher.history.copy_(history)
        cursor = 0
        for r, count in enumerate(lens):
            ids[cursor:cursor + count].copy_(tokens[r, :count])
            positions[cursor:cursor + count].copy_(pos[r, :count])
            cursor += count
        graph.replay()
        reference = torch.cat([expected[r, :count] for r, count in enumerate(lens)])
        assert torch.equal(out[:cursor].cpu(), reference), (step, lens, "graph hash mismatch")
        assert torch.equal(hasher.history.cpu(), history), "graph verify committed history"
        # Padding must hash as an entirely blocked predecessor window.
        padded = cpu.hash_windows(torch.zeros((tier - cursor, 4), dtype=torch.int64),
                                  torch.ones((tier - cursor, 4), dtype=torch.bool))[0]
        assert torch.equal(out[cursor:].cpu(), padded), "graph padding hashes differ"
    return 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for name, fn in (("staging", lambda: check_staging(args.sglang_root, args.device)),
                     ("admission", lambda: check_admission(args.sglang_root)),
                     ("sparse_request_indices", lambda: check_sparse_requests(args.sglang_root, args.device)),
                     ("sparse_metadata_wiring", lambda: check_sparse_metadata(args.sglang_root, args.device)),
                     ("forward_and_commit", lambda: check_forward(args.sglang_root, args.device)),
                     ("graph_replay", lambda: check_graph(args.sglang_root) if args.device == "cuda" else 0)):
        try:
            results[name] = dict(passed=True, cases=fn())
        except Exception as exc:
            results[name] = dict(passed=False, error=type(exc).__name__ + ": " + str(exc))
    results["device"] = args.device
    results["source"] = {str(p.relative_to(args.sglang_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (args.sglang_root / "python/sglang/srt/layers/engram.py",
                                   args.sglang_root / "python/sglang/kernels/ops/embeddings/engram_hash.py")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
    return 0 if all(v["passed"] for v in results.values() if isinstance(v, dict) and "passed" in v) else 1


if __name__ == "__main__":
    raise SystemExit(main())
