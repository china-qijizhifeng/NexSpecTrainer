"""CPU contract tests for prefix ownership and speculative slot allocation."""

from array import array
import gc
import importlib
import random
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

from specforge.hybrid.config import HybridConfig
from specforge.hybrid.ngram import NgramResult
from specforge.hybrid.selection import select_chains, verify_lengths


class Request:
    def __init__(self, slot, ids):
        self.kv = SimpleNamespace(req_pool_idx=slot)
        self.full_untruncated_fill_ids = array("q", ids)
        self.retraction_count = 0


class HistoryTests(unittest.TestCase):
    def setUp(self):
        kernels = ModuleType("specforge.hybrid.kernels")
        kernels.write_history = lambda *_: self.fail("CPU prefill must not run a decode kernel")
        utils = ModuleType("sglang.srt.utils")
        self.transfers = []

        def transfer(ids, **kwargs):
            self.transfers.append(list(ids))
            return torch.tensor(list(ids), **kwargs)

        utils.async_h2d = transfer
        self.modules = patch.dict(sys.modules, {kernels.__name__: kernels, utils.__name__: utils})
        self.modules.start()
        runtime = importlib.import_module("specforge.hybrid.sglang_runtime")
        self.runtime = runtime.HybridRuntime(
            SimpleNamespace(calibrator=None, coefficients=lambda: {}, fused_verify_io=False), "cpu", "unused")
        self.runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((3, 70000))))

    def tearDown(self):
        self.modules.stop()
        sys.modules.pop("specforge.hybrid.sglang_runtime", None)

    def prefill(self, req, size):
        self.runtime.prefill(SimpleNamespace(reqs=[req], seq_lens_cpu=torch.tensor([size])))
        self.assertEqual(self.runtime.history[req.kv.req_pool_idx, :size].tolist(),
                         list(req.full_untruncated_fill_ids[:size]))
        self.assertEqual(self.runtime.lengths[req.kv.req_pool_idx].item(), size)

    def test_64k_chunks_copy_each_token_once(self):
        req = Request(1, range(65536))
        for end in range(4096, 65537, 4096):
            self.prefill(req, end)
        self.assertEqual([len(row) for row in self.transfers], [4096] * 16)
        self.assertEqual(sum(map(len, self.transfers)), 65536)

    def test_cached_prefix_and_slot_reuse_seed_complete_new_owner(self):
        first = Request(1, range(12000))
        second = Request(1, [7] * 12000)
        self.prefill(first, 8192)
        self.prefill(second, 10000)
        self.prefill(second, 12000)
        self.prefill(first, 12000)
        self.assertEqual([len(row) for row in self.transfers], [8192, 10000, 2000, 12000])

    def test_rebuilt_or_shortened_prefix_is_reseeded(self):
        req = Request(1, range(12000))
        self.prefill(req, 8192)
        req.full_untruncated_fill_ids = array("q", [42] * 12000)
        self.prefill(req, 10000)
        self.prefill(req, 4096)
        self.prefill(req, 8192)
        self.prefill(req, 8192)
        self.assertEqual([len(row) for row in self.transfers], [8192, 10000, 4096, 4096])

    def test_request_and_prefix_are_not_retained_by_pool(self):
        req = Request(1, range(4096))
        self.prefill(req, 4096)
        owner, prefix = weakref.ref(req), weakref.ref(req.full_untruncated_fill_ids)
        del req
        gc.collect()
        self.assertIsNone(owner())
        self.assertIsNone(prefix())

    def test_retraction_reseeds_even_if_scheduler_keeps_array(self):
        req = Request(1, range(12000))
        self.prefill(req, 8192)
        req.retraction_count = 1
        self.prefill(req, 10000)
        self.assertEqual([len(row) for row in self.transfers], [8192, 10000])

    def test_invalid_prefix_does_not_publish_new_owner(self):
        req = Request(1, range(12))
        for size in (-1, 13, 70001):
            with self.assertRaises(ValueError):
                self.runtime.prefill(SimpleNamespace(reqs=[req], seq_lens_cpu=torch.tensor([size])))
        self.assertIsNone(self.runtime._owners[1])
        self.assertFalse(self.transfers)

    def test_compact_tier_uses_captured_grid_for_non_captured_batch(self):
        class Layout(SimpleNamespace):
            @classmethod
            def from_verify_lens_device(cls, **values):
                return cls(**values, extend_start_loc=None, qo_indptr_device=None)

        native = ModuleType("sglang.srt.speculative.ragged_verify")
        native.RaggedVerifyLayout = Layout
        context = ModuleType("sglang.srt.runtime_context")
        context.get_exec = lambda: SimpleNamespace(graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 2, 4]))))
        self.runtime.config = SimpleNamespace(compact_verify=True, fused_verify_io=False, model_horizon=5,
            verify_width=16, extra_budget=lambda *_: None)
        self.runtime._verify_layout = None
        with patch.dict(sys.modules, {native.__name__: native, context.__name__: context}):
            for lengths, tier in (([5], 6), ([15], 16), ([15, 15, 15], 64), ([5, 15, 5], 32)):
                self.runtime.last_selection = SimpleNamespace(
                    survival=torch.ones((len(lengths), 15)), lengths=torch.tensor(lengths))
                layout = self.runtime.cap_layout(None)
                self.assertEqual(layout.graph_num_tokens, tier)
                self.assertEqual(layout.verify_lens_cpu, [value + 1 for value in lengths])
                self.assertEqual(layout.total_verify_tokens, sum(lengths) + len(lengths))
                self.assertIn(layout.graph_num_tokens, (6, 12, 16, 24, 32, 64))

    def test_reallocating_pool_releases_old_graph_buffers(self):
        self.runtime._draft_graphs['previous-pool'] = object()
        self.runtime.alloc_memory_pool(SimpleNamespace(req_to_token=torch.empty((2, 64))))
        self.assertFalse(self.runtime._draft_graphs)
        self.assertEqual(tuple(self.runtime.history.shape), (2, 64))

    def test_sampling_batch_keeps_mtp_and_does_not_scan_or_raise(self):
        native = ModuleType("sglang.srt.speculative.dspark_components.dspark_draft")
        native.DraftBlockResult = native.DraftProposal = SimpleNamespace
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9, draft_graph=False)
        mtp = torch.tensor([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])
        confidence = torch.full((2, 5), 0.8)
        block = SimpleNamespace(draft_tokens=mtp, corrected_logits=None, greedy_draft=True,
                                greedy_mask=torch.tensor([False, True]), temperatures=torch.tensor([0.7, 0.0]))
        proposal = SimpleNamespace(draft_block=block, draft_block_ids=mtp, confidence=confidence, folded=True)
        batch = SimpleNamespace(req_pool_indices=torch.tensor([1, 2]),
                                sampling_info=SimpleNamespace(is_all_greedy=False))
        module = sys.modules["specforge.hybrid.sglang_runtime"]
        with patch.dict(sys.modules, {native.__name__: native}), \
                patch.object(module, "write_history") as write, \
                patch.object(module, "scan", side_effect=AssertionError("sampling must skip scan")):
            result = self.runtime.propose(batch, torch.tensor([7, 9]), torch.tensor([3, 4]), proposal)
        self.assertEqual(self.runtime.fallback_reason, "non_greedy_batch")
        self.assertEqual(self.runtime.last_selection.source.tolist(), [0, 0])
        self.assertEqual(self.runtime.last_selection.lengths.tolist(), [5, 5])
        self.assertTrue(torch.equal(result.draft_block.draft_tokens[:, :5], mtp))
        self.assertTrue(torch.equal(result.verify_ids[:, 0], torch.tensor([3, 4])))
        self.assertFalse(result.folded)
        write.assert_called_once()

    def test_compact_av_reuses_planner_tier_without_reading_device_caps(self):
        class Layout(SimpleNamespace):
            @classmethod
            def from_verify_lens_device(cls, **values):
                return cls(**values)

        native = ModuleType("sglang.srt.speculative.ragged_verify")
        native.RaggedVerifyLayout = Layout
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True)
        self.runtime.last_selection = SimpleNamespace(lengths=torch.tensor([5, 7], dtype=torch.int32))
        planned = Layout(verify_lens=torch.tensor([3, 15], dtype=torch.int32), graph_num_tokens=32)
        with patch.dict(sys.modules, {native.__name__: native}), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError("AV must not use D2H")):
            result = self.runtime.cap_layout(planned, budget=16)
        self.assertEqual(result.graph_num_tokens, 32)
        self.assertEqual(result.verify_lens.tolist(), [3, 8])

    def test_av_rightsizing_reads_only_wide_single_request_caps(self):
        class Layout(SimpleNamespace):
            @classmethod
            def from_verify_lens_device(cls, **values):
                return cls(**values, extend_start_loc=None, qo_indptr_device=None)

        native = ModuleType("sglang.srt.speculative.ragged_verify")
        native.RaggedVerifyLayout = Layout
        dp = ModuleType("sglang.srt.layers.dp_attention")
        dp.is_dp_attention_enabled = lambda: False
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True,
                                           rightsize_verify=True)
        with patch.dict(sys.modules, {native.__name__: native, dp.__name__: dp}):
            # The final cap can be limited by either selection or native AV.
            for selected, cap, expected_tier in ((5, 16, 6), (15, 3, 6), (15, 7, 16), (0, 1, 6)):
                self.runtime.last_selection = SimpleNamespace(lengths=torch.tensor([selected]))
                planned = Layout(verify_lens=torch.tensor([cap], dtype=torch.int32), graph_num_tokens=16)
                result = self.runtime.cap_layout(planned, budget=15)
                self.assertEqual(result.graph_num_tokens, expected_tier)
                self.assertEqual(result.verify_lens.tolist(), [min(selected + 1, cap)])
            with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected D2H")):
                for lengths, caps, tier, distributed in (([5], [6], 6, False),
                        ([5, 5], [16, 16], 32, False), ([5], [16], 16, True)):
                    dp.is_dp_attention_enabled = lambda: distributed
                    self.runtime.last_selection = SimpleNamespace(lengths=torch.tensor(lengths))
                    planned = Layout(verify_lens=torch.tensor(caps, dtype=torch.int32), graph_num_tokens=tier)
                    result = self.runtime.cap_layout(planned, budget=15)
                    self.assertEqual(result.graph_num_tokens, tier)

    def test_av_rightsizing_requires_compact_verify(self):
        with self.assertRaisesRegex(ValueError, "rightsize_verify requires compact_verify"):
            HybridConfig(uncalibrated_acceptance=0.9, rightsize_verify=True)

    def test_lookahead_av_keeps_native_caps_without_scalar_transfer(self):
        class Layout(SimpleNamespace):
            @classmethod
            def from_verify_lens_device(cls, **values):
                return cls(**values, extend_start_loc=None, qo_indptr_device=None)

        native = ModuleType("sglang.srt.speculative.ragged_verify")
        native.RaggedVerifyLayout = Layout
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True,
            fused_verify=True, lookahead_verify=True, rightsize_verify=True)
        with patch.dict(sys.modules, {native.__name__: native}), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError("lookahead waited for cap")), \
                patch.object(torch.Tensor, "item", side_effect=AssertionError("lookahead read device scalar")):
            for short, selected, cap, original, expected in (
                    (True, 5, 16, 16, 6), (False, 5, 16, 16, 16),
                    (False, 15, 3, 16, 16), (True, 5, 3, 6, 6)):
                self.runtime._active_lookahead_short = short
                self.runtime.last_selection = SimpleNamespace(lengths=torch.tensor([selected]))
                planned = Layout(verify_lens=torch.tensor([cap]), graph_num_tokens=original)
                result = self.runtime.cap_layout(planned, budget=15)
                self.assertEqual(result.graph_num_tokens, expected)
                self.assertTrue(torch.equal(result.verify_lens, torch.tensor([min(selected+1, cap)])))

    def test_lookahead_header_rejects_late_stale_and_reused_slots(self):
        from specforge.hybrid.lookahead import LookaheadPlan, UNKNOWN_HINT

        req = Request(1, range(30))
        self.runtime._generations = torch.tensor([0, 7, 0])
        self.runtime._lookahead_cycle = 23
        event = SimpleNamespace(query=lambda: True,
            synchronize=lambda: self.fail("lookahead must never wait"))
        group = SimpleNamespace(rank=0, ranks=[0])

        def arm(length=0):
            self.runtime._lookahead_plan = LookaheadPlan(weakref.ref(req),
                weakref.ref(req.full_untruncated_fill_ids), self.runtime._lookahead_key(req),
                event, torch.tensor([length], dtype=torch.int32))

        arm()
        self.assertEqual(self.runtime.broadcast_lookahead([], group=group), [])
        self.assertEqual(self.runtime._lookahead_hint, (23, 1, 7, 0, 0))
        arm(15)
        self.runtime.broadcast_lookahead([], group=group)
        self.assertEqual(self.runtime._lookahead_hint[4], 15)
        event.query = lambda: False
        self.runtime.broadcast_lookahead([], group=group)
        self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)
        event.query = lambda: True
        for change in (lambda: setattr(req, 'retraction_count', req.retraction_count+1),
                       lambda: self.runtime._generations.add_(1),
                       lambda: setattr(req, 'full_untruncated_fill_ids', array('q', range(30))),
                       lambda: setattr(self.runtime, '_lookahead_cycle', 24)):
            arm()
            change()
            self.runtime.broadcast_lookahead([], group=group)
            self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)
        arm()
        req.kv.req_pool_idx = None  # finished request stays alive in overlap results
        self.runtime.broadcast_lookahead([], group=group)
        self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)

    def test_lookahead_uses_source_header_when_peer_event_is_late(self):
        req = Request(1, range(30))
        group = SimpleNamespace(rank=1, ranks=[0, 1], cpu_group=object())
        self.runtime._lookahead_cycle = 9
        self.runtime._lookahead_plan = SimpleNamespace(owner=lambda: req,
            ready=SimpleNamespace(query=lambda: self.fail("peer must not poll")))
        expected = (9, 1, 0, 0, 0)
        calls = []

        def broadcast(header, **_):
            calls.append(header.numel())
            from specforge.hybrid.lookahead import UNKNOWN_CONFIDENCE

            header.copy_(torch.tensor([0, *expected, *UNKNOWN_CONFIDENCE]))

        with patch.object(torch.distributed, "broadcast", side_effect=broadcast):
            self.assertEqual(self.runtime.broadcast_lookahead(None, group=group), [])
        self.assertEqual(calls, [27])
        self.assertEqual(self.runtime._lookahead_hint, expected)

    def test_busy_lookahead_ring_keeps_exact_prefix_cache_without_a_hint(self):
        from specforge.hybrid.lookahead import UNKNOWN_HINT

        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9,
            compact_verify=True, fused_verify=True, lookahead_verify=True)
        req = Request(1, range(30))
        batch = SimpleNamespace(reqs=[req], sampling_info=None)
        scans = []
        self.runtime._lookahead_graphs[256] = SimpleNamespace(replay=scans.append)
        self.runtime._lookahead_stream = object()
        self.runtime._lookahead_copies = [
            (SimpleNamespace(query=lambda: False), None, None) for _ in range(3)]
        with patch.object(torch.cuda, "Stream", side_effect=AssertionError("busy ring must not allocate")):
            self.runtime.publish_lookahead(batch, enabled=True, max_visible_len=64)
        self.assertEqual(scans, [1])
        self.assertTrue(self.runtime._matches_lookahead(req))
        self.assertIsNone(self.runtime._lookahead_plan.ready)
        self.assertEqual(self.runtime.broadcast_lookahead([], group=SimpleNamespace(rank=0, ranks=[0])), [])
        self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)
        self.assertEqual(len(self.runtime._lookahead_copies), 3)

    def test_peer_produces_lookahead_cache_without_a_d2h_copy(self):
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9,
            compact_verify=True, fused_verify=True, lookahead_verify=True)
        self.runtime._lookahead_source = False
        req = Request(1, range(30))
        scans = []
        self.runtime._lookahead_graphs[256] = SimpleNamespace(replay=scans.append)
        with patch.object(torch.cuda, 'Stream', side_effect=AssertionError('peer D2H stream')):
            self.runtime.publish_lookahead(SimpleNamespace(reqs=[req], sampling_info=None),
                enabled=True, max_visible_len=64)
        self.assertEqual(scans, [1])
        self.assertTrue(self.runtime._matches_lookahead(req))
        self.assertIsNone(self.runtime._lookahead_plan.ready)
        self.assertFalse(self.runtime._lookahead_copies)

    def test_lookahead_request_header_reuses_empty_and_nonempty_collectives(self):
        from specforge.hybrid.lookahead import broadcast_requests_and_hint, UNKNOWN_CONFIDENCE

        for requests in ([], [dict(rid='test', input_ids=[1, 2, 3])]):
            calls = []
            def broadcast(tensor, **_):
                calls.append(tensor.clone())
            hint = (4, 1, 7, 0, 3, *UNKNOWN_CONFIDENCE)
            with patch.object(torch.distributed, "broadcast", side_effect=broadcast):
                result = broadcast_requests_and_hint(requests, hint,
                    group=SimpleNamespace(rank=0, ranks=[0, 1], cpu_group=object()))
            self.assertEqual(result, (requests, hint))
            self.assertEqual(len(calls), 2 if requests else 1)
            replay = iter(calls)
            with patch.object(torch.distributed, "broadcast", side_effect=lambda t, **_: t.copy_(next(replay))):
                result = broadcast_requests_and_hint(None, (0,) * len(hint),
                    group=SimpleNamespace(rank=1, ranks=[0, 1], cpu_group=object()))
            self.assertEqual(result, (requests, hint))

    def test_native_av_uses_source_confidence_when_peer_relay_differs(self):
        from specforge.hybrid.lookahead import LookaheadPlan, UNKNOWN_HINT

        overlap = ModuleType('sglang.srt.managers.overlap_utils')
        overlap.CONFIDENCE_RELAY_RING_LAG = 2
        overlap.ResolvedConfidence = SimpleNamespace
        req = Request(1, range(30))
        batch = SimpleNamespace(reqs=[req])
        key = self.runtime._lookahead_key(req)
        self.runtime._lookahead_plan = LookaheadPlan(weakref.ref(req),
            weakref.ref(req.full_untruncated_fill_ids), key)
        ready = SimpleNamespace(query=lambda: True)
        relay = SimpleNamespace(initialized=True, ring_pos=4, copy_done=[ready]*3,
            conf_ring=torch.zeros(3, 3, 15), gen_ring=torch.ones(3, 3, dtype=torch.int64))
        expected = torch.linspace(0.97, 0.01, 15).reshape(1, -1)
        relay.conf_ring[2, 1].copy_(expected[0])
        with patch.dict(sys.modules, {overlap.__name__: overlap}):
            self.runtime.resolve_confidence(batch, SimpleNamespace(confidence_relay=relay))
            calls = []
            with patch.object(torch.distributed, 'broadcast', side_effect=lambda t, **_: calls.append(t.clone())):
                self.runtime.broadcast_lookahead([], group=SimpleNamespace(rank=0, ranks=[0, 1], cpu_group=None))
            self.assertEqual(len(calls), 1)
            source = self.runtime.resolve_confidence(batch, SimpleNamespace(confidence_relay=relay))
            self.assertTrue(torch.equal(source.confidence, expected))
            # A peer's pinned row can contain different confidence or be late;
            # only the source header may feed its native budget calculation.
            relay.conf_ring.fill_(1)
            ready.query = lambda: self.fail('peer must not poll AV readiness')
            with patch.object(torch.distributed, 'broadcast', side_effect=lambda t, **_: t.copy_(calls[0])):
                self.runtime.broadcast_lookahead(None, group=SimpleNamespace(rank=1, ranks=[0, 1], cpu_group=None))
            peer = self.runtime.resolve_confidence(batch, SimpleNamespace(confidence_relay=relay))
            self.assertTrue(torch.equal(peer.confidence, expected))
            self.assertTrue(torch.equal(source.generation, peer.generation))
            self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)
            req.retraction_count += 1
            self.assertIsNone(self.runtime.resolve_confidence(batch, SimpleNamespace(confidence_relay=relay)))

    def test_lookahead_proposal_consumes_exact_prefix_once(self):
        from specforge.hybrid.lookahead import LookaheadPlan, UNKNOWN_HINT

        native = ModuleType("sglang.srt.speculative.dspark_components.dspark_draft")
        native.DraftBlockResult = native.DraftProposal = SimpleNamespace
        self.runtime.config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True,
            fused_verify=True, lookahead_verify=True, draft_graph=False)
        req = Request(1, range(30))
        plan = LookaheadPlan(weakref.ref(req), weakref.ref(req.full_untruncated_fill_ids),
            self.runtime._lookahead_key(req), SimpleNamespace(query=lambda: True), torch.tensor([0]))
        self.runtime._lookahead_plan = plan
        self.runtime._lookahead_hint = (*plan.key, 0)
        mtp = torch.tensor([[31, 32, 33, 34, 35]])
        block = SimpleNamespace(draft_tokens=mtp, greedy_draft=True, greedy_mask=torch.tensor([True]),
            temperatures=torch.tensor([0.0]))
        proposal = SimpleNamespace(draft_block=block, draft_block_ids=mtp, confidence=torch.ones(1, 5), folded=True)
        batch = SimpleNamespace(reqs=[req], sampling_info=None, req_pool_indices=torch.tensor([1]))
        selection = SimpleNamespace(tokens=torch.zeros(1, 15, dtype=torch.int64), survival=torch.zeros(1, 15))
        with patch.dict(sys.modules, {native.__name__: native}), \
                patch.object(self.runtime, "select", return_value=selection) as select:
            self.runtime.propose(batch, torch.tensor([30]), torch.tensor([40]), proposal)
            self.assertTrue(select.call_args.kwargs['cached_ngram'])
            self.assertTrue(self.runtime._active_lookahead_short)
            self.assertIsNone(self.runtime._lookahead_plan)
            self.assertEqual(self.runtime._lookahead_hint, UNKNOWN_HINT)
            self.runtime.propose(batch, torch.tensor([30]), torch.tensor([40]), proposal)
            self.assertFalse(select.call_args.kwargs['cached_ngram'])
            self.assertFalse(self.runtime._active_lookahead_short)


class AllocationTests(unittest.TestCase):
    def test_budgets_against_independent_ranked_positions(self):
        rng = random.Random(42)
        for batch in (0, 1, 2, 4, 17):
            for _ in range(15):
                lengths = [rng.randrange(16) for _ in range(batch)]
                scores = [[rng.choice((0.0, 1e-7, 1e-6, 0.2, 0.5, 1.0)) for _ in range(15)]
                          for _ in lengths]
                survival = torch.tensor(scores, dtype=torch.float32).reshape(batch, 15)
                for budget in (0, 1, 5, 15, batch * 15, batch * 15 + 3):
                    ranked = sorted((-float(survival[row, pos]), pos, row)
                        for row in range(batch) for pos in range(lengths[row])
                        if survival[row, pos] >= 1e-6)
                    expected = [1] * batch
                    for _, _, row in ranked[:budget]:
                        expected[row] += 1
                    actual = verify_lengths(survival, torch.tensor(lengths, dtype=torch.int32), budget)
                    self.assertEqual(actual.tolist(), expected, (batch, budget))
                    self.assertEqual(actual.dtype, torch.int32)
                    device = verify_lengths(survival, torch.tensor(lengths, dtype=torch.int32),
                                            torch.tensor(budget, dtype=torch.int32))
                    self.assertEqual(device.tolist(), expected, (batch, budget))

    def test_none_budget_preserves_unthresholded_length(self):
        self.assertEqual(verify_lengths(torch.zeros((2, 15)), torch.tensor([5, 15]), None).tolist(), [6, 16])

    def test_runtime_optimization_flags_are_explicit_booleans(self):
        config = HybridConfig(uncalibrated_acceptance=0.9)
        self.assertTrue(config.draft_graph)
        self.assertFalse(config.fused_verify)
        self.assertFalse(config.compact_verify)
        self.assertFalse(config.fused_verify_io)
        self.assertFalse(config.rightsize_verify)
        for key in ("draft_graph", "fused_verify", "compact_verify", "fused_verify_io", "rightsize_verify"):
            with self.assertRaises(ValueError):
                HybridConfig(uncalibrated_acceptance=0.9, **{key: "false"})

    def test_compact_verify_can_be_enabled_without_fused_accept(self):
        config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True)
        self.assertTrue(config.compact_verify)
        self.assertFalse(config.fused_verify)

    def test_fused_io_requires_compact_and_can_fuse_acceptance(self):
        config = HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True, fused_verify_io=True)
        self.assertTrue(config.fused_verify_io)
        HybridConfig(uncalibrated_acceptance=0.9, compact_verify=True, fused_verify_io=True, fused_verify=True)
        with self.assertRaises(ValueError):
            HybridConfig(uncalibrated_acceptance=0.9, fused_verify_io=True)

    def test_extension_mode_never_replaces_a_different_mtp_prefix(self):
        mtp = torch.tensor([[1, 2, 3, 4, 5], [9, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
        tokens = torch.tensor([list(range(1, 16))] * 3)
        ngram = NgramResult(tokens, torch.tensor([15, 15, 3]), torch.tensor([15] * 3),
                            torch.ones(3), torch.tensor([15] * 3))
        selected = select_chains(mtp, torch.full((3, 5), 0.7), ngram,
                                 torch.full((3, 15), 0.99), mode="extension")
        self.assertEqual(selected.source.tolist(), [2, 0, 0])
        self.assertEqual(selected.lengths.tolist(), [15, 5, 5])
        self.assertTrue(torch.equal(selected.tokens[:, :5], mtp))
        self.assertFalse(selected.tokens[1:, 5:].any())


if __name__ == "__main__":
    unittest.main()
