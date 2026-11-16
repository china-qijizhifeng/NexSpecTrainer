"""Compact verify data movement. No floating-point arithmetic or reductions."""

import triton
import triton.language as tl


@triton.jit
def _pack_verify(Slots, Prefix, Indptr, Anchors, Drafts, Table,
                 Positions, Cache, Tokens, Window,
                 BS: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr,
                 AS: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
                 TS0: tl.constexpr, TS1: tl.constexpr, NBITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = row < N
    total = tl.load(Indptr + BS)
    valid = in_bounds & (row < total)
    # Right-bound search skips empty requests, with no fixed request-count limit.
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BS, tl.int32)
    for _ in range(NBITS):
        mid = (lo + hi) // 2
        end = tl.load(Indptr + tl.minimum(mid + 1, BS))
        right = (lo < hi) & (end <= row)
        hi = tl.where((lo < hi) & ~right, mid, hi)
        lo = tl.where(right, mid + 1, lo)
    req = tl.minimum(lo, BS - 1)
    start = tl.load(Indptr + req)
    col = row - start
    prefix = tl.load(Prefix + req, mask=valid, other=0).to(tl.int64)
    slot = tl.load(Slots + req, mask=valid, other=0).to(tl.int64)
    pos = prefix + col
    loc = tl.load(Table + slot * TS0 + pos * TS1, mask=valid, other=0)
    anchor = tl.load(Anchors + req * AS, mask=valid & (col == 0), other=0)
    draft = tl.load(Drafts + req * DS0 + (col - 1) * DS1,
                    mask=valid & (col > 0), other=0)
    tl.store(Positions + row, tl.where(valid, pos, 0), mask=in_bounds)
    tl.store(Cache + row, loc, mask=in_bounds)
    tl.store(Tokens + row, tl.where(col == 0, anchor, draft), mask=in_bounds)
    tl.store(Window + row, tl.where(valid, req * WIDTH + col, -1), mask=in_bounds)


def pack_verify(batch, layout, anchors, drafts, table, out, stride):
    _pack_verify[(triton.cdiv(layout.graph_num_tokens, 128),)](
        batch.req_pool_indices, batch.seq_lens, layout.qo_indptr_device,
        anchors, drafts, table, out.positions, out.verify_cache_loc, out.verify_ids, out.window_index,
        layout.verify_lens.numel(), layout.graph_num_tokens, stride,
        anchors.stride(0), drafts.stride(0), drafts.stride(1), table.stride(0), table.stride(1),
        layout.verify_lens.numel().bit_length(), 128,
    )


@triton.jit
def _scatter_verify(Logits, Hidden, Lengths, Indptr, OutLogits, OutHidden,
                    WIDTH: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                    LS0: tl.constexpr, LS1: tl.constexpr,
                    HS0: tl.constexpr, HS1: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req, col = row // WIDTH, row % WIDTH
    valid = col < tl.load(Lengths + req)
    source = tl.load(Indptr + req) + col
    # A single launch copies both tensors; each CTA touches one output only.
    if tile < tl.cdiv(V, BLOCK):
        d = tile * BLOCK + tl.arange(0, BLOCK)
        logit_values = tl.load(Logits + source * LS0 + d * LS1, mask=valid & (d < V), other=0)
        tl.store(OutLogits + row * V + d, logit_values, mask=d < V)
    else:
        d = (tile - tl.cdiv(V, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        hidden_values = tl.load(Hidden + source * HS0 + d * HS1, mask=valid & (d < H), other=0)
        tl.store(OutHidden + row * H + d, hidden_values, mask=d < H)


def scatter_verify(logits, hidden, layout, out_logits, out_hidden, stride):
    block = 1024
    grid = (out_logits.shape[0], triton.cdiv(logits.shape[1], block) + triton.cdiv(hidden.shape[1], block))
    _scatter_verify[grid](
        logits, hidden, layout.verify_lens, layout.qo_indptr_device, out_logits, out_hidden,
        stride, logits.shape[1], hidden.shape[1], logits.stride(0), logits.stride(1),
        hidden.stride(0), hidden.stride(1), block,
    )
