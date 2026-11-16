"""Differentially check proposal replay and the patched native verify epilogue.

Native tensor methods and kernels are extracted from the pinned source files.
Model workers, TP collectives and KV contents are outside this module gate;
struct containers and worker imports use a small facade, with no model weights.
"""

from __future__ import annotations

import argparse
import ast
from array import array
from contextlib import nullcontext
import hashlib
import importlib
import importlib.util
import logging
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import json


class Struct(SimpleNamespace):
    def __init_subclass__(cls, **kwargs):
        pass

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if hasattr(self, "__post_init__"):
            self.__post_init__()


def install_module(name, module):
    parts = name.split(".")
    for index in range(1, len(parts)):
        parent = ".".join(parts[:index])
        if parent not in sys.modules:
            value = ModuleType(parent)
            value.__path__ = []
            sys.modules[parent] = value
    sys.modules[name] = module


def load_native(root, relative, names, namespace):
    path = root / "python/sglang" / relative
    module = ModuleType("hybrid_gate_" + path.stem)
    module.__file__ = str(path)
    module.__dict__.update(namespace)
    sys.modules[module.__name__] = module
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError("native acceptance symbols changed: " + str(path))
    selected = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(selected)
    exec(compile(selected, str(path), "exec"), module.__dict__)
    return module


def native_facade(root, torch):
    if torch.cuda.is_available():
        import triton
        import triton.language as tl
    else:
        triton = SimpleNamespace(jit=lambda fn=None, **_: fn if fn else lambda value: value)
        tl = SimpleNamespace()
    namespace = dict(torch=torch, triton=triton, tl=tl, msgspec=SimpleNamespace(Struct=Struct),
        inputs_on_cuda=lambda *args, **kwargs: any(isinstance(value, torch.Tensor) and value.is_cuda
            for value in (*args, *kwargs.values())), _is_npu=False)
    dflash = load_native(root, "kernels/ops/speculative/dflash.py",
        ["_fused_correct_drafts_and_bonus_kernel", "compute_dflash_correct_drafts_and_bonus"], namespace)
    namespace["compute_dflash_correct_drafts_and_bonus"] = dflash.compute_dflash_correct_drafts_and_bonus
    accept = load_native(root, "kernels/ops/speculative/dspark/dspark_accept.py", [
        "AcceptGreedy", "accept_greedy", "accept_greedy_triton", "_row_argmax",
        "_gather_row_bonus_kernel", "gather_row_bonus_triton", "CapCorrectLen", "cap_correct_len",
        "_cap_correct_len_kernel", "cap_correct_len_triton", "FinalizeAcceptLensResult", "FinalizeAcceptLens",
        "finalize_accept_lens", "_finalize_accept_lens_kernel", "finalize_accept_lens_triton"], namespace)
    window = load_native(root, "kernels/ops/speculative/dspark/dspark_verify_window.py",
        ["BuildOutTokens", "build_out_tokens", "_build_out_tokens_kernel", "build_out_tokens_triton"], namespace)
    indptr = load_native(root, "kernels/ops/speculative/ragged_verify_kernels.py",
        ["QoIndptrResult", "BuildQoIndptr", "build_qo_indptr", "_qo_indptr_kernel", "build_qo_indptr_triton"], namespace)
    install_module("sglang.kernels.ops.speculative.ragged_verify_kernels", indptr)
    layout = load_native(root, "srt/speculative/ragged_verify.py", ["RaggedVerifyLayout"], namespace)
    install_module("sglang.srt.speculative.ragged_verify", layout)
    draft = load_native(root, "srt/speculative/dspark_components/dspark_draft.py",
                        ["DraftBlockResult", "DraftProposal"], namespace)
    install_module("sglang.srt.speculative.dspark_components.dspark_draft", draft)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(
        decode=SimpleNamespace(bs=[1, 2, 4]))))
    install_module(context.__name__, context)
    utils = ModuleType("sglang.srt.utils")
    utils.async_h2d = lambda ids, **kwargs: torch.tensor(list(ids), **kwargs)
    install_module(utils.__name__, utils)
    namespace.update(AcceptGreedy=accept.AcceptGreedy, FinalizeAcceptLens=accept.FinalizeAcceptLens,
        BuildOutTokens=window.BuildOutTokens, envs=SimpleNamespace(
            SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH=SimpleNamespace(get=lambda: False)),
        logger=logging.getLogger(__name__), SpecTpSyncSite=SimpleNamespace(DSPARK_ACCEPT_GRAPH="graph"))
    epilogue = load_native(root, "srt/speculative/dspark_components/dspark_verify.py",
        ["AcceptOuts", "StaticVerifyIO", "DsparkVerifyEpilogue", "build_accept_outs"], namespace)
    return draft, layout, epilogue


def capture_tier_gate(root):
    """Record actual capture iteration and shape preparation without a GPU/model."""
    path = root / 'python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py'
    tree = ast.parse(path.read_text())
    runner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DecodeCudaGraphRunner')
    nodes = [node for node in runner.body if isinstance(node, ast.FunctionDef)
             and node.name in ('_capture_one_stream', 'capture_one_shape')]
    namespace = dict(get_available_gpu_memory=lambda *_args, **_kwargs: 1,
        get_parallel=lambda: SimpleNamespace(tp_rank=1, tp_group=None),
        capture_lora_variant=lambda *_: nullcontext(), _set_capture_attention_variant=lambda *_: None,
        torch_compile_decoration=SimpleNamespace(patch_model=lambda *_args, **_kwargs: nullcontext(None)),
        get_exec=lambda: SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False)))
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), 'exec'), namespace)
    records = []
    for ragged in (False, True):
        calls = []
        fake = SimpleNamespace(ragged_verify_mode=ragged, capture_num_tokens=[6, 16],
            capture_bs=[1], captured_req_width=16, compile_bs=[], record_nolora_graph=False,
            model_runner=SimpleNamespace(device='unused', gpu_id=0, model=None),
            _ragged_capture_slots=lambda tokens: min(tokens, 1),
            _attention_varies_at=lambda _: False, _set_profile_trace_tag=lambda *_: None,
            capture_one_shape=lambda size, *_: calls.append(size))
        namespace['_capture_one_stream'](fake)
        assert calls == ([16, 6] if ragged else [1]), calls
        class Prepared(Exception):
            pass
        shapes = []
        def prepare(bs, num_tokens):
            shapes.append((bs, num_tokens))
            raise Prepared
        fake.capture_prepare = prepare
        for size in calls:
            try:
                namespace['capture_one_shape'](fake, size, None)
            except Prepared:
                pass
        assert shapes == ([(1, 16), (1, 6)] if ragged else [(1, 16)]), shapes
        records.append(dict(ragged=ragged, captured_sizes=calls, prepared_shapes=shapes))
    return records


def sampler_buffer_gate(root, torch):
    sampler = load_native(root, 'srt/speculative/dspark_components/dspark_draft_sampler.py',
        ['DsparkDraftSampler', 'maybe_build_draft_sampler'], dict(torch=torch,
            DraftParams=Struct, logger=logging.getLogger(__name__), megakernel_draft_sampler=lambda _: None,
            envs=SimpleNamespace(SGLANG_OPT_DSV41_DSPARK_MID_FOLD=SimpleNamespace(get=lambda: True))))
    path = root / 'python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py'
    tree = ast.parse(path.read_text())
    worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DSparkWorkerV2')
    method = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == '_maybe_build_draft_sampler')
    records = []
    for batch in (1, 4):
        for hybrid in (False, True):
            gamma = 5
            verifier = torch.empty(batch * (15 if hybrid else gamma), dtype=torch.int64)
            model = SimpleNamespace(markov_head=object(), sample_from_anchor=True,
                confidence_head=SimpleNamespace(proj=SimpleNamespace(weight=torch.empty(1))))
            fake = SimpleNamespace(_hybrid=object() if hybrid else None,
                _verify_epilogue=SimpleNamespace(draft_tokens_buf=verifier), draft_model=model,
                gamma=gamma, device='cpu', _target_tp_rank=0, _proposer=SimpleNamespace(noise=None),
                _greedy_draft=True, _tp_sync=None, _sharded_accept=False)
            calls = []
            def factory(**kwargs):
                calls.append(kwargs)
                return sampler.maybe_build_draft_sampler(**kwargs)
            namespace = dict(maybe_build_draft_sampler=factory, get_exec=lambda: SimpleNamespace(
                graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[batch])))))
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
            result = namespace['_maybe_build_draft_sampler'](fake)
            assert result.gamma == gamma and result.max_bs == batch
            assert result.out.shape == (batch * gamma,)
            assert result.verify_ids.shape == (batch, gamma + 1)
            assert result.confidence_out.shape == (batch, gamma)
            if hybrid:
                assert calls[0]['out'] is None and result.out is not verifier
            else:
                assert result.out is verifier
            records.append(dict(batch=batch, hybrid=hybrid, shared_output=result.out is verifier,
                draft_tokens=list(result.out.shape), verify_ids=list(result.verify_ids.shape),
                confidence=list(result.confidence_out.shape)))
    return records


def make_runtime(torch, graph=True, runtime_class=None):
    from specforge.hybrid.config import HybridConfig
    from specforge.hybrid.sglang_runtime import HybridRuntime

    runtime_class = runtime_class or HybridRuntime
    runtime = runtime_class(HybridConfig(uncalibrated_acceptance=0.9, extra_budget_per_request=15,
                                       draft_graph=graph), "cuda", "unused")
    runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((8, 69632), device="cuda", dtype=torch.int32)))
    return runtime


def proposal_gate(torch, draft):
    runtime = make_runtime(torch)
    eager = make_runtime(torch, graph=False)
    report = []
    for batch_size in (1, 4):
        caps_seen = set()
        tokens = torch.tensor([[91, 92, 93, 94, 95]] * batch_size, device="cuda")
        confidence = torch.full((batch_size, 5), 0.8, device="cuda")
        block = draft.DraftBlockResult(draft_tokens=tokens, corrected_logits=None,
            greedy_mask=torch.ones(batch_size, dtype=torch.bool, device="cuda"),
            temperatures=torch.zeros(batch_size, device="cuda"), greedy_draft=True)
        proposal = draft.DraftProposal(draft_block_ids=torch.zeros((batch_size, 5), device="cuda", dtype=torch.int64),
                                      draft_block=block, confidence=confidence, folded=True)
        slots = torch.arange(1, batch_size + 1, device="cuda", dtype=torch.int64)
        prefix = torch.full((batch_size,), 31, device="cuda", dtype=torch.int64)
        anchor = torch.full((batch_size,), 15, device="cuda", dtype=torch.int64)
        schedule = SimpleNamespace(req_pool_indices=slots, sampling_info=None)
        for repeat in range(6):
            # Change all five captured inputs, including slot order and history.
            slots.copy_(torch.roll(slots, 1))
            prefix.fill_(31 + repeat)
            anchor.fill_(15 if repeat % 2 == 0 else 87)
            tokens.fill_(91 + repeat)
            confidence.fill_(0.7 + repeat / 100)
            history = torch.arange(runtime.history.shape[1], device="cuda", dtype=torch.int32)
            history[:15] = torch.arange(1, 16, device="cuda", dtype=torch.int32)
            history[17 + repeat:31 + repeat] = torch.arange(1, 15, device="cuda", dtype=torch.int32)
            for current in (runtime, eager):
                current.history.copy_(history.expand_as(current.history))
                current.lengths.fill_(int(prefix[0]))
            got = runtime.propose(schedule, prefix, anchor, proposal)
            expected = eager.propose(schedule, prefix, anchor, proposal)
            for key in ("tokens", "lengths", "source", "survival"):
                torch.testing.assert_close(getattr(runtime.last_selection, key), getattr(eager.last_selection, key), rtol=0, atol=0)
            torch.testing.assert_close(got.verify_ids, expected.verify_ids, rtol=0, atol=0)
            torch.testing.assert_close(runtime.cap_layout(None).verify_lens, eager.cap_layout(None).verify_lens, rtol=0, atol=0)
            torch.testing.assert_close(runtime.history, eager.history, rtol=0, atol=0)
            caps_seen.update(runtime.cap_layout(None).verify_lens.tolist())
        assert caps_seen == {6, 16}, caps_seen
        report.append(dict(batch=batch_size, changed_input_replays=6))
    assert len(runtime._draft_graphs) == 2
    # A captured region has its own private temporaries and is reused in place.
    return runtime, eager, schedule, prefix, anchor, proposal, report


def epilogue_gate(torch, native, device):
    if device == "cuda":
        runtime = make_runtime(torch)
        runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((17, 128), device=device, dtype=torch.int32)))
    else:
        # CPU history writes implement only the kernel seam; native accept,
        # finalize and output assembly below still use their real tensor methods.
        runtime = SimpleNamespace(commits=[])
        runtime.commit_captured = lambda *values: runtime.commits.append(tuple(value.clone() for value in values))
    sync = SimpleNamespace(enabled=lambda _: False, sync=lambda *_: None)
    epilogue = native.DsparkVerifyEpilogue(max_bs=16, verify_num_draft_tokens=16, device=device,
                                         tp_sync=sync, hybrid_runtime=runtime, fused_accept_tail=True)
    cases = 0
    for raw in range(16):
        candidates = torch.arange(10, 26, device=device, dtype=torch.int64).expand(16, -1).contiguous()
        predictions = torch.full((16, 16), 50, device=device, dtype=torch.int64)
        predictions[:, :raw] = candidates[:, 1:raw + 1]
        logits = torch.full((256, 64), -10.0, device=device)
        logits.scatter_(1, predictions.reshape(-1, 1), 10.0)
        prefix = torch.full((16,), 20, device=device, dtype=torch.int64)
        caps = torch.arange(1, 17, device=device, dtype=torch.int32)
        io = native.StaticVerifyIO(candidates=candidates, logits=logits, hidden=torch.zeros((256, 8), device=device),
            seq_lens=prefix, req_pool_indices=torch.arange(1, 17, device=device, dtype=torch.int64),
            out_cache_loc=torch.zeros(256, device=device, dtype=torch.int64), positions=torch.zeros(256, device=device, dtype=torch.int64))
        for armed in (False, True):
            if device == "cuda":
                runtime.history.fill_(-7)
                runtime.lengths.fill_(20)
            epilogue.begin_static_step(16, armed, verify_lens=caps)
            epilogue.run_static(io, accept=epilogue._accept_static_greedy, gate=epilogue.inject_gate_buf)
            actual = epilogue.read_accept(16)
            accepted = [min(raw, cap - 1) for cap in range(1, 17)]
            assert actual.correct_len.tolist() == accepted
            assert actual.commit_lens.tolist() == [count + 1 for count in accepted]
            assert actual.cap_trim_lens.tolist() == [raw - count for count in accepted]
            for row, count in enumerate(accepted):
                expected = list(range(11, 11 + count)) + [int(predictions[row, count])]
                assert actual.out_tokens[row, :count + 1].tolist() == expected
                if device == "cuda":
                    assert runtime.lengths[row + 1].item() == (21 + count if armed else 20)
                    if armed:
                        assert runtime.history[row + 1, 20:21 + count].tolist() == candidates[row, :count + 1].tolist()
                    else:
                        assert runtime.history[row + 1, 20:36].tolist() == [-7] * 16
            cases += 16
    replays = 0
    if device == "cuda":
        epilogue.begin_static_step(16, False, verify_lens=caps)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            epilogue.run_static(io, accept=epilogue._accept_static_greedy, gate=epilogue.inject_gate_buf)
        for cap in (6, 16, 1, 6):
            caps.fill_(cap)
            epilogue.begin_static_step(16, True, verify_lens=caps)
            runtime.history.fill_(-7)
            graph.replay()
            assert epilogue.commit_lens_buf.tolist() == [cap] * 16
            assert runtime.lengths[1:].tolist() == [20 + cap] * 16
            assert runtime.history[1, 20:20 + cap].tolist() == candidates[0, :cap].tolist()
            replays += 1
    return dict(scenarios=cases, changed_cap_graph_replays=replays, device=device,
                scope="real patched epilogue and native tensor methods, synthetic logits; no model or TP")


def measure(torch, current, schedule, prefix, anchor, proposal):
    for _ in range(10):
        current.propose(schedule, prefix, anchor, proposal)
        current.cap_layout(None)
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record()
        for _ in range(100):
            current.propose(schedule, prefix, anchor, proposal)
            current.cap_layout(None)
        end.record()
        end.synchronize()
        samples.append(dict(mean_cuda_ms=start.elapsed_time(end) / 100,
                            mean_wall_ms=1000 * (time.perf_counter() - wall) / 100))
    return dict(samples=samples, repeats_per_sample=100,
                median_cuda_ms=sorted(row["mean_cuda_ms"] for row in samples)[2],
                median_wall_ms=sorted(row["mean_wall_ms"] for row in samples)[2])


def load_baseline(root):
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        sys.modules[name] = value
        spec.loader.exec_module(value)
        return value

    selection = module("specforge.hybrid._baseline_selection", root / "selection.py")
    runtime = module("specforge.hybrid._baseline_runtime", root / "sglang_runtime.py")
    runtime.verify_lengths = selection.verify_lengths
    return runtime.HybridRuntime


def benchmark(torch, draft, baseline_class):
    records = []
    runtimes = {"optimized_eager": make_runtime(torch, graph=False),
                "optimized_graph": make_runtime(torch)}
    if baseline_class is not None:
        runtimes["previous_eager"] = make_runtime(torch, runtime_class=baseline_class)
    for batch_size in (1, 4):
        tokens = torch.full((batch_size, 5), 91, device="cuda", dtype=torch.int64)
        confidence = torch.full((batch_size, 5), 0.8, device="cuda")
        proposal = draft.DraftProposal(draft_block_ids=tokens, confidence=confidence, folded=True,
            draft_block=draft.DraftBlockResult(draft_tokens=tokens, corrected_logits=None,
                greedy_mask=torch.ones(batch_size, device="cuda", dtype=torch.bool),
                temperatures=torch.zeros(batch_size, device="cuda"), greedy_draft=True))
        schedule = SimpleNamespace(req_pool_indices=torch.arange(1, batch_size + 1, device="cuda"),
                                   sampling_info=None)
        anchor = torch.full((batch_size,), 15, device="cuda", dtype=torch.int64)
        for context in (8192, 32768, 65536):
            prefix = torch.full((batch_size,), context, device="cuda", dtype=torch.int64)
            history = torch.arange(69632, device="cuda", dtype=torch.int32)
            history[:15] = torch.arange(1, 16, device="cuda", dtype=torch.int32)
            history[context - 14:context] = torch.arange(1, 15, device="cuda", dtype=torch.int32)
            result = dict(batch=batch_size, prefix_tokens=context, variants={})
            for name, current in runtimes.items():
                current.history.copy_(history.expand_as(current.history))
                current.lengths.fill_(context)
                current.propose(schedule, prefix, anchor, proposal)
                if name == "previous_eager":
                    for field in ("tokens", "survival", "lengths", "source"):
                        torch.testing.assert_close(getattr(current.last_selection, field),
                            getattr(runtimes["optimized_graph"].last_selection, field), rtol=0, atol=0)
                    torch.testing.assert_close(current.cap_layout(None).verify_lens,
                        runtimes["optimized_graph"].cap_layout(None).verify_lens, rtol=0, atol=0)
                result["variants"][name] = measure(torch, current, schedule, prefix, anchor, proposal)
            records.append(result)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--baseline-root", type=Path)
    args = parser.parse_args()
    import torch

    draft, _, native = native_facade(args.sglang_root, torch)
    tiers = capture_tier_gate(args.sglang_root)
    sampler_buffers = sampler_buffer_gate(args.sglang_root, torch)
    if args.cpu_only:
        result = dict(passed=True, epilogue=epilogue_gate(torch, native, "cpu"), gpu_tested=False)
    else:
        assert torch.cuda.is_available()
        _, _, _, _, _, _, cases = proposal_gate(torch, draft)
        result = dict(passed=True, gpu=torch.cuda.get_device_name(), proposal=cases,
                      timings=benchmark(torch, draft, load_baseline(args.baseline_root) if args.baseline_root else None),
                      epilogue=epilogue_gate(torch, native, "cuda"), gpu_tested=True)
        if args.baseline_root:
            result["baseline_source_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in args.baseline_root.glob("*.py")}
    result["native_source_sha256"] = {str(path.relative_to(args.sglang_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in args.sglang_root.rglob("*.py")}
    result['capture_tiers'] = tiers
    result['sampler_buffers'] = sampler_buffers
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
