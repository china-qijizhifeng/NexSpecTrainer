"""Native V4.1 adapter. Target/draft KV commits stay owned by SGLang.

The separate token-ID pool follows the same pool slots. Prefill appends chunks
for each owner and reseeds cache hits/retractions. Decode writes the current
anchor and accepted verify inputs; slot reuse cannot expose earlier requests.
"""

import hashlib
import json
from bisect import bisect_left
from pathlib import Path
import weakref

import torch

from .kernels import write_history
from .ngram import scan
from .lookahead import (LookaheadPlan, UNKNOWN_HINT, UNKNOWN_CONFIDENCE,
                        broadcast_requests_and_hint, confidence_snapshot)
from .selection import ChainSelection, estimate_ngram, select_chains, verify_lengths


class HybridRuntime:
    def __init__(self, config, device, model_path):
        self.config = config
        self.device = device
        if config.calibrator:
            provenance = json.loads(Path(config.calibrator).read_text())["provenance"]
            for key, name in (("target", "config.json"), ("tokenizer", "tokenizer.json")):
                actual = hashlib.sha256((Path(model_path) / name).read_bytes()).hexdigest()
                if provenance.get(key) != actual:
                    raise ValueError(f"Hybrid calibrator {key} fingerprint differs from native serving model")
            if provenance.get("temperature") != 0:
                raise ValueError("Hybrid v1 calibrator must use greedy target trajectories")
        # SGLang creates the target/draft workers before allocating their shared
        # request pool. The scheduler binds its final dimensions in the pool phase.
        self.history = self.lengths = None
        self.coefficients = {key: torch.as_tensor(value, dtype=torch.float32, device=device)
                             for key, value in config.coefficients().items()}
        self.last_selection = None
        self.fallback_reason = None
        self.lookahead_status = None
        self._draft_graphs = {}
        self._lookahead_graphs = {}
        self._cached_extension_buffers = None
        self._lookahead_plan = None
        self._lookahead_hint = UNKNOWN_HINT
        self._lookahead_cycle = 0
        self._active_lookahead_short = False
        self._lookahead_copies = []
        self._lookahead_stream = None
        self._lookahead_source = True
        self._confidence_relay = None
        self._confidence_lag = None
        self._confidence_snapshot = UNKNOWN_CONFIDENCE
        self.epilogue = None
        self.verify_io = None
        if config.fused_verify_io:
            from .verify_io import CompactVerifyIO

            self.verify_io = CompactVerifyIO(config.verify_width)

    def alloc_memory_pool(self, req_pool):
        self._draft_graphs.clear()
        self._lookahead_graphs.clear()
        self._cached_extension_buffers = None
        self.history = torch.empty(req_pool.req_to_token.shape, dtype=torch.int32, device=self.device)
        self.lengths = torch.zeros(self.history.shape[0], dtype=torch.int32, device=self.device)
        self._owners = [None] * self.history.shape[0]
        self._seeded = [0] * self.history.shape[0]
        self._generations = getattr(req_pool, "req_generation", None)
        self._clear_lookahead()
        if getattr(self.config, "lookahead_verify", False):
            self._ngram_cache = torch.zeros((self.history.shape[0], self.config.max_draft + 4),
                                            dtype=torch.int32, device=self.device)

    def prefill(self, batch):
        # These are scheduler-owned CPU prefixes, not a synchronization of
        # model output. Seeding a cached prefix is necessary on request reuse.
        from sglang.srt.utils import async_h2d

        self._clear_lookahead()

        if batch.seq_lens_cpu is None:
            raise ValueError("Hybrid prefill requires scheduler CPU prefix lengths")
        for req, size in zip(batch.reqs, batch.seq_lens_cpu.tolist(), strict=True):
            slot = req.kv.req_pool_idx
            if not 0 <= slot < self.history.shape[0] or not 0 <= size <= self.history.shape[1]:
                raise ValueError("Hybrid prefill prefix/slot exceeds token history")
            owner = self._owners[slot]
            fill = req.full_untruncated_fill_ids
            retractions = req.retraction_count
            same_prefix = (owner is not None and owner[0]() is req and owner[1]() is fill
                           and owner[2] == retractions)
            start = self._seeded[slot] if same_prefix else 0
            if size < start:
                start = 0
            # The pinned scheduler maintains this array in place. get_fill_ids()
            # would first copy the whole accumulated prefix before slicing it.
            ids = fill[start:size]
            if len(ids) != size - start:
                raise ValueError("Hybrid prefill prefix/slot exceeds token history")
            if ids:
                self.history[slot, start:size].copy_(async_h2d(ids, dtype=torch.int32, device=self.history.device))
            self.lengths[slot].fill_(size)
            self._owners[slot] = (weakref.ref(req), weakref.ref(fill), retractions)
            self._seeded[slot] = size

    def select(self, slots, prefix_lens, anchors, mtp_tokens, confidence, slot_price,
               *, mtp_only=False, max_visible_len=None, cached_ngram=False):
        """GPU-only proposal path, shared by eager execution and captured replay."""
        write_history(self.history, self.lengths, slots, prefix_lens, anchors,
                      torch.ones_like(prefix_lens, dtype=torch.int32))
        if mtp_only:
            padding = self.config.max_draft - mtp_tokens.shape[1]
            return ChainSelection(
                torch.nn.functional.pad(mtp_tokens, (0, padding)),
                torch.nn.functional.pad(confidence.float().cumprod(1), (0, padding)),
                torch.full_like(slots, mtp_tokens.shape[1], dtype=torch.int32),
                torch.zeros_like(slots, dtype=torch.int32),
            )
        if cached_ngram:
            from .kernels import load_ngram_cache

            ngram = load_ngram_cache(self._ngram_cache, slots)
        else:
            ngram = scan(self.history, self.lengths, slots, min_match=self.config.min_match,
                         max_match=self.config.max_match, max_draft=self.config.max_draft,
                         max_visible_len=max_visible_len)
        return select_chains(mtp_tokens, confidence, ngram,
                             estimate_ngram(ngram, self.coefficients),
                             slot_price=slot_price, contains=self.config.contains, mode=self.config.mode)

    def propose(self, batch, prefix_lens, anchor, proposal, slot_price=None,
                planned_budget=None, max_visible_len=None):
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult, DraftProposal

        block = proposal.draft_block
        if not block.greedy_draft:
            raise ValueError("Hybrid selection requires a deterministic greedy MTP proposal")
        # Native sampling already supports deterministic, point-mass MTP drafts.
        # Fall back for the whole mixed batch; raising in decode kills the server.
        mtp_only = batch.sampling_info is not None and not batch.sampling_info.is_all_greedy
        self.fallback_reason = "non_greedy_batch" if mtp_only else None
        cached_ngram = False
        self._active_lookahead_short = False
        self.lookahead_status = None
        if self.config.lookahead_verify:
            if not mtp_only and len(batch.reqs) == 1:
                req = batch.reqs[0]
                cached_ngram = self._matches_lookahead(req)
                # The header is one TP-source decision. Never query a rank-local
                # CUDA event here: different graph shapes would break collectives.
                key = self._lookahead_key(req)
                self._active_lookahead_short = (self._lookahead_hint[:4] == key
                    and self._lookahead_hint[4] <= self.config.model_horizon)
                self.lookahead_status = ("short" if self._active_lookahead_short else
                    "long" if self._lookahead_hint[:4] == key else "unready" if cached_ngram else "cold")
            self._lookahead_plan = None  # each exact-prefix cache is consumed once
            self._lookahead_hint = UNKNOWN_HINT
            self._lookahead_cycle += 1
        anchors = anchor.reshape(-1, 1).contiguous()
        if proposal.confidence is None:
            raise ValueError("native Hybrid Spark requires the original MTP confidence head")
        if self.config.extra_budget_per_request is not None:
            slot_price = None  # Fixed-budget runs use their configured price.
        price = self.config.slot_price if slot_price is None else slot_price
        budget = self.config.extra_budget(anchors.shape[0], planned_budget)
        if budget is None:
            budget = anchors.shape[0] * self.config.max_draft
        # Round the host bound to a tile to avoid a new graph at every token.
        bound = self.history.shape[1] if max_visible_len is None else min(
            self.history.shape[1], ((max_visible_len + 255) // 256) * 256)
        if cached_ngram or mtp_only:
            bound = self.history.shape[1]  # neither graph scans the history
        inputs = (batch.req_pool_indices, prefix_lens, anchors, block.draft_tokens, proposal.confidence)
        fused_cached = (anchors.is_cuda and self.config.draft_graph and cached_ngram
                        and self.config.mode == "extension" and self.config.slot_price == 0
                        and self.config.extra_budget_per_request == self.config.max_draft)
        if fused_cached:
            selected, verify_ids, captured_layout = self._cached_extension(inputs)
        elif anchors.is_cuda and self.config.draft_graph:
            key = (tuple((tuple(t.shape), t.dtype) for t in inputs), mtp_only, cached_ngram, bound)
            if key not in self._draft_graphs:
                self._draft_graphs[key] = HybridDraftGraph(self, inputs, mtp_only=mtp_only,
                                                           max_visible_len=bound, cached_ngram=cached_ngram)
            selected, verify_ids, captured_layout = self._draft_graphs[key].replay(inputs, price, budget)
        else:
            selected = self.select(*inputs, price, mtp_only=mtp_only, max_visible_len=bound,
                                   cached_ngram=cached_ngram)
            verify_ids = torch.cat((anchors, selected.tokens), dim=1)
            captured_layout = None
        self.last_selection = selected
        self._verify_layout = captured_layout
        if self.epilogue is not None and self.config.compact_verify and not fused_cached:
            self.epilogue.draft_tokens_buf[:selected.tokens.numel()].copy_(selected.tokens.reshape(-1))
        new_block = DraftBlockResult(draft_tokens=selected.tokens, corrected_logits=None,
                                     greedy_mask=block.greedy_mask, temperatures=block.temperatures,
                                     greedy_draft=True)
        # verify_ids from the folded native sampler has only six columns. The
        # new chain must rebuild it; native draft graph capture remains usable.
        return DraftProposal(draft_block_ids=proposal.draft_block_ids, draft_block=new_block,
                             confidence=selected.survival, confidence_raw=None,
                             verify_ids=verify_ids, folded=proposal.folded and self.epilogue is not None)

    def _cached_extension(self, inputs):
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
        from .kernels import cached_extension

        slots, prefix_lens, anchors, mtp_tokens, confidence = inputs
        if self._cached_extension_buffers is None:
            def empty(shape, dtype):
                return torch.empty(shape, device=slots.device, dtype=dtype)

            selected = ChainSelection(empty((1, self.config.max_draft), mtp_tokens.dtype),
                empty((1, self.config.max_draft), torch.float32), empty((1,), torch.int32),
                empty((1,), torch.int32))
            ids = empty((1, self.config.verify_width), anchors.dtype)
            layout = RaggedVerifyLayout(verify_lens=empty((1,), torch.int32),
                graph_num_tokens=self.config.verify_width, extend_start_loc=empty((1,), torch.int32),
                qo_indptr_device=empty((2,), torch.int32))
            coefficients = torch.cat([self.coefficients[name].reshape(-1)
                for name in ("intercepts", "match", "agreement", "full", "copy")])
            self._cached_extension_buffers = selected, ids, layout, coefficients
        selected, ids, layout, coefficients = self._cached_extension_buffers
        draft_out = (self.epilogue.draft_tokens_buf if self.epilogue is not None else selected.tokens)
        cached_extension(self.history, self.lengths, slots, prefix_lens, anchors, mtp_tokens,
            confidence, self._ngram_cache, coefficients, selected, ids, layout, draft_out,
            contains=self.config.contains)
        return selected, ids, layout

    def cap_layout(self, layout, *, budget=None):
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        selected = self.last_selection
        budget = self.config.extra_budget(selected.lengths.shape[0], budget)
        if layout is not None:
            # Native AV has already budgeted, synchronized across TP and chosen
            # a host graph tier from the delayed relay. Preserve its cap/budget
            # allocation, including the native tie breaker.
            if selected.lengths.is_cuda:
                from .kernels import cap_verify_layout

                lens, starts, indptr = cap_verify_layout(selected.lengths, layout.verify_lens)
                capped = RaggedVerifyLayout(verify_lens=lens, graph_num_tokens=layout.graph_num_tokens,
                                           extend_start_loc=starts, qo_indptr_device=indptr)
            else:
                lens = torch.minimum(selected.lengths + 1, layout.verify_lens)
                capped = RaggedVerifyLayout.from_verify_lens_device(
                    verify_lens=lens, graph_num_tokens=layout.graph_num_tokens)
            tier = layout.graph_num_tokens
            if (self.config.lookahead_verify and lens.numel() == 1
                    and self._active_lookahead_short):
                tier = min(tier, self.config.model_horizon + 1)
            elif (not self.config.lookahead_verify and self.config.rightsize_verify and lens.numel() == 1
                    and tier > self.config.model_horizon + 1):
                from sglang.srt.layers.dp_attention import is_dp_attention_enabled

                # DP's synchronized graph tier must stay owned by the planner.
                # At batch one, only wide AV rounds pay for this scalar read;
                # narrow rounds retain the asynchronous native path.
                if not is_dp_attention_enabled() and int(lens.cpu()[0]) <= self.config.model_horizon + 1:
                    tier = self.config.model_horizon + 1
            if tier == layout.graph_num_tokens:
                return capped
            return RaggedVerifyLayout(verify_lens=lens, graph_num_tokens=tier,
                                     extend_start_loc=capped.extend_start_loc,
                                     qo_indptr_device=capped.qo_indptr_device)
        if self._verify_layout is not None:
            if layout is None and not self.config.compact_verify:
                return self._verify_layout
            lens = self._verify_layout.verify_lens
        else:
            lens = verify_lengths(selected.survival, selected.lengths, budget)
        if getattr(self.config, "lookahead_verify", False) and lens.numel() == 1:
            tier = (self.config.model_horizon + 1 if self._active_lookahead_short
                    else self.config.verify_width)
            if self._verify_layout is not None:
                # The preceding scan's length is a conservative upper bound:
                # when it fits five, either selected chain also fits five.
                # Only the host graph tier changes; the proposal's CSR is final.
                return RaggedVerifyLayout(verify_lens=lens, graph_num_tokens=tier,
                    extend_start_loc=self._verify_layout.extend_start_loc,
                    qo_indptr_device=self._verify_layout.qo_indptr_device)
            return RaggedVerifyLayout.from_verify_lens_device(
                verify_lens=lens, graph_num_tokens=tier)
        if self.config.compact_verify:
            from sglang.srt.runtime_context import get_exec

            # Graph admission needs a host shape. Read only the tiny cap vector,
            # once, and reuse it for native CPU metadata instead of a second D2H.
            host_lens = lens.cpu().tolist()
            total = sum(host_lens)
            grid = sorted({bs * width for bs in get_exec().graph.cuda_graph_config.decode.bs
                           for width in (self.config.model_horizon + 1, self.config.verify_width)})
            tier = grid[bisect_left(grid, total)] if total <= grid[-1] else total
            # Keep the tier on the capture grid, including non-captured batch
            # sizes. Padding beyond the live batch is owned by native replay.
            if self.config.fused_verify_io and layout is None and self._verify_layout is not None:
                result = self._verify_layout
            else:
                result = RaggedVerifyLayout.from_verify_lens_device(verify_lens=lens, graph_num_tokens=tier)
            return RaggedVerifyLayout(verify_lens=lens, graph_num_tokens=tier,
                extend_start_loc=result.extend_start_loc, qo_indptr_device=result.qo_indptr_device,
                verify_lens_cpu=host_lens, total_verify_tokens=total)
        return RaggedVerifyLayout.from_verify_lens_device(verify_lens=lens,
            graph_num_tokens=layout.graph_num_tokens if layout is not None else lens.shape[0] * self.config.verify_width)

    def commit(self, batch, prefix_lens, verify_ids, commit_lens):
        write_history(self.history, self.lengths, batch.req_pool_indices, prefix_lens,
                      verify_ids, commit_lens)

    def commit_captured(self, slots, prefix_lens, verify_ids, commit_lens, verify_lens, gate, bonus_tokens=None):
        # Negative counts skip even the length store for unarmed/padded rows.
        counts = torch.where((verify_lens > 0) & (gate != 0), commit_lens, -1)
        write_history(self.history, self.lengths, slots, prefix_lens, verify_ids, counts)
        if self.config.lookahead_verify and slots.numel() == 1 and bonus_tokens is not None:
            live = (verify_lens > 0) & (gate != 0)
            write_history(self.history, self.lengths, slots, prefix_lens + commit_lens,
                          bonus_tokens.reshape(-1, 1), torch.where(live, 1, -1).to(torch.int32))

    def publish_lookahead(self, batch, *, enabled, max_visible_len=None):
        """Copy one next-step length while the host submits the next MTP draft."""
        if not self.config.lookahead_verify:
            return
        if (not enabled or len(batch.reqs) != 1
                or (batch.sampling_info is not None and not batch.sampling_info.is_all_greedy)):
            self._clear_lookahead()
            return
        req = batch.reqs[0]
        slot = req.kv.req_pool_idx
        bound = self.history.shape[1] if max_visible_len is None else min(
            self.history.shape[1], ((max_visible_len + 255) // 256) * 256)
        if bound not in self._lookahead_graphs:
            self._lookahead_graphs[bound] = HybridLookaheadGraph(self, bound)
        self._lookahead_graphs[bound].replay(slot)
        # Every rank produces the cache, even when its optional host copy is
        # delayed. Rank-local D2H readiness must not change draft graph capture.
        self._lookahead_plan = LookaheadPlan(weakref.ref(req),
            weakref.ref(req.full_untruncated_fill_ids), self._lookahead_key(req))
        if not self._lookahead_source:
            return  # peers consume the source header and need no host copy
        available = next((entry for entry in self._lookahead_copies if entry[0].query()), None)
        if available is None and len(self._lookahead_copies) >= 3:
            # A delayed copy must not grow an unbounded pinned ring, or force
            # a GPU wait to reclaim an entry. Only the host hint is dropped.
            return
        if self._lookahead_stream is None:
            self._lookahead_stream = torch.cuda.Stream(device=self.history.device)
        if available is None:
            ready = torch.cuda.Event()
            host_length = torch.empty(1, dtype=torch.int32, pin_memory=True)
            device_length = torch.empty(1, dtype=torch.int32, device=self.history.device)
            self._lookahead_copies.append((ready, host_length, device_length))
        else:
            ready, host_length, device_length = available
        # Snapshot on the producer stream: a later verify may overwrite the
        # pool cache while this side stream is still copying to the CPU.
        device_length.copy_(self._ngram_cache[slot, self.config.max_draft:self.config.max_draft + 1])
        self._lookahead_stream.wait_stream(torch.cuda.current_stream(self.history.device))
        with torch.cuda.stream(self._lookahead_stream):
            host_length.copy_(device_length, non_blocking=True)
            ready.record()
        self._lookahead_plan.ready = ready
        self._lookahead_plan.length = host_length
        # Ring entries remain alive across prefill/retraction and are reused
        # only after their copies finish; no pinned allocation per steady step.

    def _clear_lookahead(self):
        self._lookahead_plan = None
        self._lookahead_hint = UNKNOWN_HINT
        self._active_lookahead_short = False
        self._confidence_snapshot = UNKNOWN_CONFIDENCE

    def _lookahead_key(self, req):
        slot = req.kv.req_pool_idx
        generation = int(self._generations[slot]) if self._generations is not None else 0
        return self._lookahead_cycle, slot, generation, req.retraction_count

    def _matches_lookahead(self, req):
        plan = self._lookahead_plan
        return (plan is not None and plan.owner() is req
                and plan.prefix() is req.full_untruncated_fill_ids
                and req.kv.req_pool_idx == plan.key[1]
                and plan.key == self._lookahead_key(req))

    def broadcast_lookahead(self, requests, *, group, exchange=None):
        """Scheduler control hook: piggyback a ready hint on its size header."""
        hint = UNKNOWN_HINT
        confidence = UNKNOWN_CONFIDENCE
        self._lookahead_source = group.rank == group.ranks[0]
        if self._lookahead_source:
            plan = self._lookahead_plan
            req = plan.owner() if plan is not None else None
            if req is not None and self._matches_lookahead(req):
                if plan.ready is not None and plan.ready.query():
                    hint = (*plan.key, int(plan.length[0]))
                if self._confidence_lag is not None:
                    confidence = confidence_snapshot(self._confidence_relay, plan.key,
                                                     lag=self._confidence_lag)
        requests, control = broadcast_requests_and_hint(
            requests, (*hint, *confidence), group=group, exchange=exchange)
        self._lookahead_hint, self._confidence_snapshot = control[:5], control[5:]
        return requests

    def resolve_confidence(self, batch, future_map):
        """Give native AV one source snapshot, even if peers' copies are late.

        The scheduler calls this after its existing request broadcast. Binding
        the relay here also covers bootstrap without changing scheduler setup.
        Missing/stale snapshots conservatively use native's no-history path.
        """
        from sglang.srt.managers.overlap_utils import CONFIDENCE_RELAY_RING_LAG, ResolvedConfidence

        self._confidence_relay = future_map.confidence_relay
        self._confidence_lag = CONFIDENCE_RELAY_RING_LAG
        if len(batch.reqs) != 1:
            return None
        req = batch.reqs[0]
        snapshot = self._confidence_snapshot
        if (not snapshot[0] or not self._matches_lookahead(req)
                or snapshot[1:5] != self._lookahead_key(req)):
            return None
        words = torch.tensor(snapshot[6:], dtype=torch.int64).to(torch.int32)
        return ResolvedConfidence(confidence=words.view(torch.float32).reshape(1, -1),
                                  generation=torch.tensor([snapshot[5]], dtype=torch.int64))


class HybridLookaheadGraph:
    """Scan the committed prefix once, after verify, at its scheduler bound."""

    def __init__(self, runtime, bound):
        from .kernels import store_ngram_cache

        self.slot = torch.full((1,), -1, dtype=torch.int64, device=runtime.history.device)
        live = torch.ones(1, dtype=torch.int32, device=runtime.history.device)

        def run():
            result = scan(runtime.history, runtime.lengths, self.slot,
                min_match=runtime.config.min_match, max_match=runtime.config.max_match,
                max_draft=runtime.config.max_draft, max_visible_len=bound)
            store_ngram_cache(runtime._ngram_cache, self.slot, result, live, live)

        stream = torch.cuda.Stream(device=runtime.history.device)
        stream.wait_stream(torch.cuda.current_stream(runtime.history.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            run()
        torch.cuda.current_stream(runtime.history.device).wait_stream(stream)

    def replay(self, slot):
        self.slot.fill_(slot)
        self.graph.replay()


class HybridDraftGraph:
    """Capture scan/selection allocations with device-side price and budget.

    Warmup and capture use invalid request slots, so they cannot mutate a live
    request. Each real replay stages all changing inputs, including pool slots.
    Output buffers remain owned by the graph until the next sequential replay.
    """

    def __init__(self, runtime, inputs, *, mtp_only=False, max_visible_len=None, cached_ngram=False):
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        self.inputs[0].fill_(-1)
        for value in self.inputs[1:]:
            value.zero_()
        self.price = torch.zeros((), device=inputs[0].device, dtype=torch.float32)
        self.budget = torch.zeros((), device=inputs[0].device, dtype=torch.int32)

        def run():
            from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

            selected = runtime.select(*self.inputs, self.price, mtp_only=mtp_only,
                                      max_visible_len=max_visible_len, cached_ngram=cached_ngram)
            ids = torch.cat((self.inputs[2], selected.tokens), dim=1)
            lens = verify_lengths(selected.survival, selected.lengths, self.budget)
            layout = RaggedVerifyLayout.from_verify_lens_device(
                verify_lens=lens, graph_num_tokens=lens.shape[0] * runtime.config.verify_width)
            return selected, ids, layout

        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
        with torch.cuda.stream(stream):
            # Compile Triton kernels and populate the allocator before capture.
            for _ in range(3):
                run()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = run()
        torch.cuda.current_stream(inputs[0].device).wait_stream(stream)

    def replay(self, inputs, price, budget):
        for target, source in zip(self.inputs, inputs, strict=True):
            target.copy_(source)
        self.price.fill_(price)
        self.budget.fill_(budget)
        self.graph.replay()
        return self.outputs
