"""Tiled GPU suffix search and committed-history writes."""

import torch
import triton
import triton.language as tl

from .ngram import NgramResult


@triton.jit
def _scan_tiles(H, L, R, Scores, C: tl.constexpr, S: tl.constexpr,
                NT: tl.constexpr, MIN: tl.constexpr, MAX: tl.constexpr,
                BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(R + row)
    valid_slot = (slot >= 0) & (slot < S)
    size = tl.load(L + slot, valid_slot, other=0)
    valid_size = (size >= MIN + 1) & (size <= C)
    end = tile * BLOCK + tl.arange(0, BLOCK)
    live = valid_slot & valid_size & (end < size - 1)
    n = tl.full((BLOCK,), 0, tl.int32)
    for j in tl.static_range(MAX):
        a = tl.load(H + slot.to(tl.int64) * C + end - j,
                    live & (end >= j), other=-1)
        b = tl.load(H + slot.to(tl.int64) * C + size - 1 - j,
                    valid_slot & valid_size & (size > j), other=-2)
        same = live & (end >= j) & (n == j) & (a == b)
        n += same.to(tl.int32)
    score = tl.where(live & (n >= MIN), n.to(tl.int64) * (C + 1) + end + 1, -1)
    first = tl.max(score, 0)
    second = tl.max(tl.where(score == first, -1, score), 0)
    base = (row * NT + tile) * 2
    tl.store(Scores + base, first)
    tl.store(Scores + base + 1, second)


@triton.jit
def _scan_reduce(H, L, R, Scores, Tokens, Lengths, Match, Agree, Copy,
                 C: tl.constexpr, S: tl.constexpr, NT: tl.constexpr,
                 MAX: tl.constexpr, D: tl.constexpr, REDUCE: tl.constexpr,
                 D_P2: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(R + row)
    size = tl.load(L + slot, (slot >= 0) & (slot < S), other=0)
    i = tl.arange(0, REDUCE)
    scores = tl.load(Scores + row * NT * 2 + i, i < NT * 2, other=-1)
    first = tl.max(scores, 0)
    second = tl.max(tl.where(scores == first, -1, scores), 0)
    found = first >= 0
    n = tl.where(found, first // (C + 1), 0).to(tl.int32)
    end = first % (C + 1) - 1
    end2 = second % (C + 1) - 1
    count = tl.where(found, tl.minimum(D, size - end - 1), 0)
    j = tl.arange(0, D_P2)
    tok = tl.load(H + slot.to(tl.int64) * C + end + 1 + j,
                  found & (j < count), other=0)
    tl.store(Tokens + row * D + j, tok.to(tl.int64), j < D)
    next1 = tl.load(H + slot.to(tl.int64) * C + end + 1, found, other=0)
    next2 = tl.load(H + slot.to(tl.int64) * C + end2 + 1, second >= 0, other=0)
    agreement = (second < 0) | (next1 == next2)
    # Only the winning full match needs the more expensive backward extension.
    m = n
    if n == MAX:
        back = tl.arange(0, 256)
        a = tl.load(H + slot.to(tl.int64) * C + end - back,
                    found & (end >= back), other=-1)
        b = tl.load(H + slot.to(tl.int64) * C + size - 1 - back,
                    found & (size > back), other=-2)
        mismatch = (back > end) | (a != b)
        m = tl.min(tl.where(mismatch, back, 256), 0)
    tl.store(Lengths + row, count.to(tl.int32))
    tl.store(Match + row, n)
    tl.store(Agree + row, agreement.to(tl.int32))
    tl.store(Copy + row, m.to(tl.int32))


def scan_cuda(history, lengths, req_slots, min_match, max_match, max_draft, max_visible_len=None):
    batch, capacity = req_slots.numel(), history.shape[1]
    tokens = torch.empty((batch, max_draft), device=history.device, dtype=torch.int64)
    features = [torch.empty(batch, device=history.device, dtype=torch.int32) for _ in range(4)]
    if batch:
        # The scheduler supplies a conservative bound from prompt length and
        # max_new_tokens. No device scalar is read to size this launch.
        visible_bound = capacity if max_visible_len is None else min(capacity, max_visible_len)
        tiles = triton.cdiv(visible_bound, 256)
        scores = torch.empty((batch, tiles, 2), device=history.device, dtype=torch.int64)
        _scan_tiles[(batch, tiles)](history, lengths, req_slots, scores, capacity,
                                   history.shape[0], tiles, min_match, max_match, 256)
        _scan_reduce[(batch,)](history, lengths, req_slots, scores, tokens, *features,
                              capacity, history.shape[0], tiles, max_match, max_draft,
                              triton.next_power_of_2(tiles * 2),
                              triton.next_power_of_2(max_draft))
    return NgramResult(tokens, *features)


@triton.jit
def _write_history(H, L, R, P, T, N, C: tl.constexpr, S: tl.constexpr,
                   WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot, pos, count = tl.load(R + row), tl.load(P + row), tl.load(N + row)
    valid = ((slot >= 0) & (slot < S) & (pos >= 0) & (count >= 0)
             & (count <= WIDTH) & (pos + count <= C))
    j = tl.arange(0, BLOCK)
    token = tl.load(T + row * WIDTH + j, valid & (j < count) & (j < WIDTH), other=0)
    tl.store(H + slot.to(tl.int64) * C + pos + j, token,
             valid & (j < count) & (j < WIDTH))
    tl.store(L + slot, pos + count, valid)


def write_history(history, lengths, slots, positions, tokens, counts):
    """Write only confirmed verify inputs (anchor + accepted drafts), never bonus twice."""
    width = tokens.shape[1]
    if slots.numel():
        _write_history[(slots.numel(),)](history, lengths, slots, positions,
                                         tokens.contiguous(), counts,
                                         history.shape[1], history.shape[0], width,
                                         triton.next_power_of_2(width))


@triton.jit
def _verify_length_one(Survival, Length, Budget, Out, H: tl.constexpr, STRIDE: tl.constexpr,
                       DEVICE_BUDGET: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.arange(0, BLOCK)
    probability = tl.load(Survival + pos * STRIDE, pos < H, other=0.0)
    valid = (pos < H) & (pos < tl.load(Length)) & (probability >= EPS)
    count = tl.sum(valid.to(tl.int32), 0)
    budget = tl.load(Budget) if DEVICE_BUDGET else Budget
    tl.store(Out, 1 + tl.minimum(count, budget))


def verify_length_one(survival, lengths, budget, survival_eps):
    """Count a single chain's admitted slots in one launch, without a sort."""
    output = torch.empty_like(lengths, dtype=torch.int32)
    _verify_length_one[(1,)](survival, lengths, budget, output, survival.shape[1], survival.stride(1),
        isinstance(budget, torch.Tensor), survival_eps, triton.next_power_of_2(survival.shape[1]), num_warps=4)
    return output


@triton.jit
def _cap_verify_layout(Selected, Planned, Lens, Starts, Indptr, B: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    lens = tl.minimum(tl.load(Selected + row, row < B, other=0) + 1,
                      tl.load(Planned + row, row < B, other=0))
    lens = tl.where(row < B, lens, 0)
    prefix = tl.cumsum(lens, 0)
    tl.store(Lens + row, lens, row < B)
    tl.store(Starts + row, prefix - lens, row < B)
    tl.store(Indptr + row + 1, prefix, row < B)
    tl.store(Indptr, 0)


def cap_verify_layout(selected_lengths, planned_lens):
    """Fuse Hybrid cap intersection and native CSR construction."""
    batch = selected_lengths.numel()
    lens = torch.empty_like(planned_lens, dtype=torch.int32)
    starts = torch.empty_like(lens)
    indptr = torch.empty(batch + 1, dtype=torch.int32, device=lens.device)
    _cap_verify_layout[(1,)](selected_lengths, planned_lens, lens, starts, indptr,
                            batch, triton.next_power_of_2(max(1, batch)), num_warps=4)
    return lens, starts, indptr


@triton.jit
def _ngram_cache(Cache, R, Gate, Lens, Tokens, N, Match, Agree, Copy,
                 S: tl.constexpr, D: tl.constexpr, STORE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(R + row)
    live = (slot >= 0) & (slot < S)
    j = tl.arange(0, BLOCK)
    if STORE:
        live &= (tl.load(Gate) != 0) & (tl.load(Lens + row) > 0)
        tok = tl.load(Tokens + row * D + j, j < D, other=0)
        tl.store(Cache + slot * (D + 4) + j, tok.to(tl.int32), live & (j < D))
        tl.store(Cache + slot * (D + 4) + D, tl.load(N + row), live)
        tl.store(Cache + slot * (D + 4) + D + 1, tl.load(Match + row), live)
        tl.store(Cache + slot * (D + 4) + D + 2, tl.load(Agree + row), live)
        tl.store(Cache + slot * (D + 4) + D + 3, tl.load(Copy + row), live)
    else:
        tok = tl.load(Cache + slot * (D + 4) + j, live & (j < D), other=0)
        tl.store(Tokens + row * D + j, tok.to(tl.int64), j < D)
        tl.store(N + row, tl.load(Cache + slot * (D + 4) + D, live, other=0))
        tl.store(Match + row, tl.load(Cache + slot * (D + 4) + D + 1, live, other=0))
        tl.store(Agree + row, tl.load(Cache + slot * (D + 4) + D + 2, live, other=1))
        tl.store(Copy + row, tl.load(Cache + slot * (D + 4) + D + 3, live, other=0))


def store_ngram_cache(cache, slots, result, verify_lens, gate):
    horizon = result.tokens.shape[1]
    _ngram_cache[(slots.numel(),)](cache, slots, gate, verify_lens, result.tokens,
        result.lengths, result.match_len, result.agreement, result.copy_len,
        cache.shape[0], horizon, True, triton.next_power_of_2(horizon))


def load_ngram_cache(cache, slots):
    horizon, batch = cache.shape[1] - 4, slots.numel()
    tokens = torch.empty((batch, horizon), device=cache.device, dtype=torch.int64)
    fields = [torch.empty(batch, device=cache.device, dtype=torch.int32) for _ in range(4)]
    _ngram_cache[(batch,)](cache, slots, cache, cache, tokens, *fields,
        cache.shape[0], horizon, False, triton.next_power_of_2(horizon))
    return NgramResult(tokens, *fields)


@triton.jit
def _cached_extension(H, L, R, P, Anchor, Mtp, Confidence, Cache, Coeff,
                      Tokens, Survival, Lengths, Source, Ids, Lens, Starts, Indptr, DraftOut,
                      C: tl.constexpr, S: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
                      MTP_STRIDE: tl.constexpr, CONF_STRIDE: tl.constexpr,
                      CONTAINS: tl.constexpr, BLOCK: tl.constexpr):
    """One request, extension policy, full budget: no staging copies or sort."""
    j = tl.arange(0, BLOCK)
    slot, pos, anchor = tl.load(R), tl.load(P), tl.load(Anchor)
    live = (slot >= 0) & (slot < S)
    history_live = live & (pos >= 0) & (pos < C)
    tl.store(H + slot.to(tl.int64) * C + pos, anchor, history_live)
    tl.store(L + slot, pos + 1, history_live)
    ng = tl.load(Cache + slot * (D + 4) + j, live & (j < D), other=0)
    count = tl.load(Cache + slot * (D + 4) + D, live, other=0)
    match = tl.load(Cache + slot * (D + 4) + D + 1, live, other=0)
    agree = tl.load(Cache + slot * (D + 4) + D + 2, live, other=1)
    copy = tl.load(Cache + slot * (D + 4) + D + 3, live, other=0)
    mtp = tl.load(Mtp + j * MTP_STRIDE, j < M, other=0)
    confidence = tl.load(Confidence + j * CONF_STRIDE, j < M, other=1).to(tl.float32)
    ms = tl.where(j < M, tl.cumprod(confidence, axis=0), 0.0)
    # Coefficient order: beta[15], match[2], agreement, full[2], copy[2].
    beta = tl.load(Coeff + j, j < D, other=0)
    later = (j != 0).to(tl.int32)
    full = (match == 15).to(tl.float32)
    logcopy = tl.log(tl.maximum(copy, 15).to(tl.float32) / 15.0) * full
    logit = (beta + (match - 5) * tl.load(Coeff + 15 + later)
             + agree * tl.load(Coeff + 17) + full * tl.load(Coeff + 18 + later)
             + logcopy * tl.load(Coeff + 20 + later))
    conditional = tl.where((j < count) & (j < D), tl.sigmoid(logit), 0.0)
    ns = tl.cumprod(conditional, axis=0)
    extension = CONTAINS & (count > M) & (tl.sum(((j < M) & (ng != mtp)).to(tl.int32), 0) == 0)
    prefix = tl.maximum(ms, ns)
    prefix_last = tl.sum(tl.where(j == M - 1, prefix, 0.0), 0)
    tail = prefix_last * tl.cumprod(tl.where(j < M, 1.0, conditional), axis=0)
    length = tl.where(extension, count, M)
    valid = j < length
    token = tl.where(valid, tl.where(extension, ng, mtp), 0)
    survival = tl.where(valid, tl.where(extension, tl.where(j < M, prefix, tail), ms), 0.0)
    lens = 1 + tl.sum((valid & (j < D) & (survival >= 1.0e-6)).to(tl.int32), 0)
    tl.store(Tokens + j, token, j < D)
    tl.store(DraftOut + j, token, j < D)
    tl.store(Survival + j, survival, j < D)
    tl.store(Lengths, length)
    tl.store(Source, tl.where(extension, 2, 0))
    tl.store(Ids, anchor)
    tl.store(Ids + j + 1, token, j < D)
    tl.store(Lens, lens)
    tl.store(Starts, 0)
    tl.store(Indptr, 0)
    tl.store(Indptr + 1, lens)


def cached_extension(history, lengths, slots, prefix_lens, anchors, mtp_tokens, confidence,
                     cache, coefficients, selected, ids, layout, draft_out, *, contains):
    """Write reusable proposal and CSR buffers for the cached batch-one fast path."""
    _cached_extension[(1,)](history, lengths, slots, prefix_lens, anchors, mtp_tokens,
        confidence, cache, coefficients, selected.tokens, selected.survival, selected.lengths,
        selected.source, ids, layout.verify_lens, layout.extend_start_loc, layout.qo_indptr_device,
        draft_out, history.shape[1], history.shape[0], selected.tokens.shape[1], mtp_tokens.shape[1],
        mtp_tokens.stride(1), confidence.stride(1), contains, 16, num_warps=4)
