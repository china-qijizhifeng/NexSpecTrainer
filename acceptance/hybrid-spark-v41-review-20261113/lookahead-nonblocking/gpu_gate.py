"""Eight-rank acceptance of exact-prefix caching and skewed D2H readiness."""
import argparse
import ctypes
from array import array
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref
from multiprocessing import shared_memory
import time
from unittest.mock import patch

import torch
import torch.distributed as dist

SOURCE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SOURCE / "tests/gpu"))
from hybrid_runtime_optimization_acceptance import native_facade, load_native, install_module, Struct


class Request:
    def __init__(self, slot, ids):
        self.kv = SimpleNamespace(req_pool_idx=slot)
        self.full_untruncated_fill_ids = array('q', ids)
        self.retraction_count = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    group = SimpleNamespace(rank=rank, ranks=list(range(dist.get_world_size())), cpu_group=dist.group.WORLD)
    args.output_dir.mkdir(exist_ok=True)
    draft, layout, _ = native_facade(args.native_root, torch)
    from specforge.hybrid.config import HybridConfig
    from specforge.hybrid.sglang_runtime import HybridRuntime
    from specforge.hybrid.lookahead import LookaheadPlan, UNKNOWN_HINT
    from specforge.hybrid.ngram import scan
    from specforge.hybrid.kernels import load_ngram_cache

    config = HybridConfig(uncalibrated_acceptance=0.9, mode='extension',
        compact_verify=True, fused_verify=True, lookahead_verify=True,
        extra_budget_per_request=None)
    runtime = HybridRuntime(config, 'cuda', 'unused')
    runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((3, 69632), device='cuda'),
        req_generation=torch.tensor([0, 7, 0])))
    slot = torch.tensor([1], device='cuda', dtype=torch.int64)
    req = Request(1, range(40))
    batch = SimpleNamespace(reqs=[req], sampling_info=None, req_pool_indices=slot)
    cases = []

    # The captured commit includes the next anchor exactly once. Compare the
    # resulting cache with a fresh scan of an independently constructed prefix.
    for size in (128, 8192, 65536):
        for repetitive in (False, True):
            prefix = torch.arange(size, device='cuda', dtype=torch.int32)
            if repetitive:
                prefix.remainder_(23)
            runtime.history[1, :size].copy_(prefix)
            runtime.lengths[1].fill_(size)
            verify = torch.tensor([[i % 23 for i in range(16)]], device='cuda', dtype=torch.int64)
            before = torch.tensor([size], device='cuda', dtype=torch.int64)
            commit = torch.tensor([4], device='cuda', dtype=torch.int32)
            cap = torch.tensor([6], device='cuda', dtype=torch.int32)
            gate = torch.ones(1, device='cuda', dtype=torch.int32)
            bonus = torch.tensor([99], device='cuda', dtype=torch.int64)
            # Compile once, then run the actual history write in a graph.
            runtime.commit_captured(slot, before, verify, commit, cap, gate, bonus)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                runtime.commit_captured(slot, before, verify, commit, cap, gate, bonus)
            graph.replay()
            runtime.publish_lookahead(batch, enabled=True, max_visible_len=size+32)
            torch.cuda.synchronize()
            assert runtime.lengths[1].item() == size+5
            assert runtime.history[1, size:size+5].tolist() == [0, 1, 2, 3, 99]
            cached = load_ngram_cache(runtime._ngram_cache, slot)
            current = scan(runtime.history, runtime.lengths, slot, max_visible_len=size+32)
            for name in ('tokens', 'lengths', 'match_len', 'agreement', 'copy_len'):
                assert torch.equal(getattr(cached, name), getattr(current, name)), (size, repetitive, name)
            cases.append(dict(kind='committed-prefix', size=size, repetitive=repetitive))

    tokens = torch.tensor([[31, 32, 33, 34, 35]], device='cuda', dtype=torch.int64)
    block = draft.DraftBlockResult(draft_tokens=tokens, corrected_logits=None,
        greedy_mask=torch.ones(1, device='cuda', dtype=torch.bool),
        temperatures=torch.zeros(1, device='cuda'), greedy_draft=True)
    proposal = draft.DraftProposal(draft_block_ids=tokens, draft_block=block,
        confidence=torch.ones((1, 5), device='cuda'), confidence_raw=None, verify_ids=None, folded=True)
    runtime._ngram_cache.zero_()  # no match: every selected chain fits five
    for kind, expected in (('source-ready-peer-late', 6), ('source-late-peer-ready', 16),
                           ('long', 16), ('stale-generation', 16), ('retraction', 16),
                           ('next-cycle', 16), ('prefix-replaced', 16), ('released-slot', 16)):
        runtime._clear_lookahead()
        plan_key = runtime._lookahead_key(req)
        event = torch.cuda.Event()
        stream = torch.cuda.Stream()
        # Inject a real completion skew. Neither metadata polling nor TP
        # selection may wait for this work before choosing the graph shape.
        late = (rank != 0 if kind == 'source-ready-peer-late' else rank == 0
                if kind == 'source-late-peer-ready' else False)
        with torch.cuda.stream(stream):
            if late:
                torch.cuda._sleep(500_000_000)
            event.record()
        if not late:
            event.synchronize()
        runtime._lookahead_plan = LookaheadPlan(weakref.ref(req), weakref.ref(req.full_untruncated_fill_ids),
            plan_key, event, torch.tensor([15 if kind == 'long' else 0], dtype=torch.int32))
        if kind == 'stale-generation':
            runtime._generations[1] += 1
        if kind == 'retraction':
            req.retraction_count += 1
        if kind == 'next-cycle':
            runtime._lookahead_cycle += 1
        if kind == 'prefix-replaced':
            req.full_untruncated_fill_ids = array('q', range(40))
        if kind == 'released-slot':
            req.kv.req_pool_idx = None
        received = runtime.broadcast_lookahead([dict(rid='test')] if rank == 0 else None, group=group)
        assert received == [dict(rid='test')]
        if kind == 'released-slot':
            assert runtime._lookahead_hint == UNKNOWN_HINT
            req.kv.req_pool_idx = 1
        if kind == 'source-ready-peer-late' and late:
            assert not event.query(), 'test did not create the requested readiness skew'
        runtime.propose(batch, torch.tensor([40], device='cuda'), torch.tensor([99], device='cuda'),
            proposal, slot_price=0., planned_budget=15, max_visible_len=64)
        planned = layout.RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([16], device='cuda', dtype=torch.int32), graph_num_tokens=16)
        capped = runtime.cap_layout(planned, budget=15)
        assert capped.graph_num_tokens == expected, (kind, runtime.lookahead_status, runtime._lookahead_hint)
        shapes = [None] * dist.get_world_size()
        dist.all_gather_object(shapes, capped.graph_num_tokens)
        assert shapes == [expected] * dist.get_world_size(), (kind, shapes)
        assert runtime._lookahead_hint == UNKNOWN_HINT and runtime._lookahead_plan is None
        cases.append(dict(kind=kind, graph_rows=expected, all_rank_rows=shapes))
        stream.synchronize()

    # A peer may exhaust its host-copy ring while the source still has space.
    # All ranks must keep the exact-prefix GPU cache and use the same draft
    # graph path; dropping a hint must not drop the scan or require recapture.
    runtime._clear_lookahead()
    busy_stream, busy_event = torch.cuda.Stream(), torch.cuda.Event()
    with torch.cuda.stream(busy_stream):
        torch.cuda._sleep(500_000_000)
        busy_event.record()
    if rank != 0:
        runtime._lookahead_copies = [(busy_event, None, None)] * 3
    else:
        runtime._lookahead_copies = []
    runtime.publish_lookahead(batch, enabled=True, max_visible_len=65536+32)
    assert runtime._matches_lookahead(req)
    if rank != 0:
        assert runtime._lookahead_plan.ready is None
    paths = [None] * dist.get_world_size()
    dist.all_gather_object(paths, runtime._matches_lookahead(req))
    assert paths == [True] * dist.get_world_size(), paths
    runtime.broadcast_lookahead([], group=group)
    runtime.propose(batch, torch.tensor([40], device='cuda'), torch.tensor([99], device='cuda'),
        proposal, slot_price=0., planned_budget=15, max_visible_len=65536+32)
    capped = runtime.cap_layout(planned, budget=15)
    shapes = [None] * dist.get_world_size()
    dist.all_gather_object(shapes, capped.graph_num_tokens)
    assert len(set(shapes)) == 1, shapes
    busy_stream.synchronize()
    torch.cuda.synchronize()
    runtime._lookahead_copies = []
    cases.append(dict(kind='peer-ring-full-cache-retained', all_rank_cached=paths, all_rank_rows=shapes))

    # Reproduce the model stall: rank-local AV confidence can yield budget 15
    # versus 5, selecting incompatible target collective shapes. Feed actual
    # native CPU planning the source snapshot carried by the existing header.
    overlap = SimpleNamespace(CONFIDENCE_RELAY_RING_LAG=2, ResolvedConfidence=SimpleNamespace)
    install_module('sglang.srt.managers.overlap_utils', overlap)
    class CostTable(SimpleNamespace):
        pass
    namespace = dict(torch=torch, msgspec=SimpleNamespace(Struct=Struct),
        SpsCostTable=CostTable, SpsAdditiveCostTable=type('UnusedAdditive', (), {}))
    native = load_native(args.native_root, 'srt/speculative/dspark_components/dspark_planner.py',
        ['DSparkScheduleConfig', 'VerifyBudgetDecision', 'compute_verify_token_budget', '_lookup_sps_tensor'], namespace)
    table = CostTable(**json.loads((SOURCE /
        'acceptance/hybrid-spark-v41-review-20261113/calibrated-throughput/measured-sps-bs1.json').read_text()))
    cfg = native.DSparkScheduleConfig(gamma=15)
    def decide(confidence):
        decision = native.compute_verify_token_budget(history_survival_probs=confidence,
            sps_table=table, cfg=cfg)
        return decision.budget, decision.slot_price

    for source_ready in (True, False):
        runtime._clear_lookahead()
        key = runtime._lookahead_key(req)
        runtime._lookahead_plan = LookaheadPlan(weakref.ref(req), weakref.ref(req.full_untruncated_fill_ids), key)
        local = torch.ones(1, 15) if rank else torch.cat([torch.full((1, 5), .9), torch.zeros(1, 10)], dim=1)
        local_decisions = [None] * dist.get_world_size()
        dist.all_gather_object(local_decisions, decide(local))
        assert local_decisions[0][0] == 5 and all(item[0] == 15 for item in local_decisions[1:])
        ready = SimpleNamespace(query=lambda: source_ready if rank == 0 else not source_ready)
        relay = SimpleNamespace(initialized=True, ring_pos=4, copy_done=[ready]*3,
            conf_ring=local.reshape(1, 1, 15).expand(3, 3, 15).clone(),
            gen_ring=torch.full((3, 3), int(runtime._generations[1]), dtype=torch.int64))
        future = SimpleNamespace(confidence_relay=relay)
        runtime.resolve_confidence(batch, future)
        runtime.broadcast_lookahead([], group=group)
        # All peer readiness queries would now fail, so success proves that
        # the native planner reads the transported CPU row only.
        ready.query = lambda: (_ for _ in ()).throw(AssertionError('rank-local AV poll'))
        resolved = runtime.resolve_confidence(batch, future)
        result = decide(resolved.confidence) if resolved is not None else (None, None)
        decisions = [None] * dist.get_world_size()
        dist.all_gather_object(decisions, result)
        assert decisions == [result] * dist.get_world_size(), decisions
        assert result[0] == (5 if source_ready else None), result
        cases.append(dict(kind='native-av-source-ready' if source_ready else 'native-av-source-late',
            original_rank_local_decisions=local_decisions, shared_decisions=decisions))

    # Exercise the native tagged shared-memory transport with the wider header;
    # unlike gloo it requires unsigned, bounded fields and a declared row width.
    install_module('sglang.srt.utils.stale_shm_cleanup', SimpleNamespace(
        make_shm_name=lambda kind: f'{kind}-{os.getpid()}'))
    shared = load_native(args.native_root, 'srt/managers/scheduler_components/shm_tag_exchange.py',
        ['ShmTagExchange'], dict(ctypes=ctypes, shared_memory=shared_memory, torch=torch,
            dist=dist, patch=patch, os=os, time=time, _TAG_MASK=(1<<23)-1,
            _VAL_BITS=40, _VAL_MASK=(1<<40)-1))
    exchange = shared.ShmTagExchange(dist.group.WORLD, 'hybrid-lookahead-gate', width=32)
    try:
        ready.query = lambda: True
        for _ in range(8):
            runtime.broadcast_lookahead([], group=group, exchange=exchange)
            resolved = runtime.resolve_confidence(batch, future)
            assert resolved is not None and decide(resolved.confidence)[0] == 5
        dist.barrier()
    finally:
        exchange.close()
    cases.append(dict(kind='native-shared-memory-confidence-header', world=dist.get_world_size(),
        header_fields=27, collective_calls=8))

    # Noncaptured acceptance and prefill must invalidate pending plans.
    runtime.publish_lookahead(batch, enabled=False)
    assert runtime._lookahead_plan is None
    assert len(runtime._lookahead_copies) <= 3
    report = dict(rank=rank, world=dist.get_world_size(), passed=True, cases=cases,
        scope='exact committed prefix/cache and real TP control header; no model output parity claim')
    (args.output_dir / f'rank-{rank}.json').write_text(json.dumps(report, indent=2)+'\n')
    dist.barrier()
    if rank == 0:
        print('LOOKAHEAD_TP_GATE_PASSED', json.dumps(dict(world=dist.get_world_size(), cases_per_rank=len(cases))), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
