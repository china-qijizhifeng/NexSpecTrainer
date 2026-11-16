"""Reusable compact verify buffers; acceptance and KV ownership stay native."""

import torch


class CompactVerifyIO:
    def __init__(self, stride):
        self.stride = stride
        self._windows = {}
        self._outputs = {}

    def prepare(self, *, batch, layout, draft_block_ids, draft_tokens, model_runner, **_):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import RaggedVerifyWindow

        tier = layout.graph_num_tokens
        device = draft_tokens.device
        key = (device, tier)
        if key not in self._windows:
            self._windows[key] = RaggedVerifyWindow(**{
                name: torch.empty(tier, dtype=torch.int64, device=device)
                for name in ('positions', 'verify_cache_loc', 'verify_ids', 'window_index')
            })
        out = self._windows[key]
        table = model_runner.req_to_token_pool.req_to_token
        if draft_tokens.is_cuda:
            from .verify_io_kernels import pack_verify

            pack_verify(batch, layout, draft_block_ids, draft_tokens, table, out, self.stride)
        else:
            # Exact indexing oracle for CPU contract checks, including padded rows.
            for value in (out.positions, out.verify_cache_loc, out.verify_ids):
                value.zero_()
            out.window_index.fill_(-1)
            for req, count in enumerate(layout.verify_lens.tolist()):
                start = int(layout.qo_indptr_device[req])
                prefix, slot = int(batch.seq_lens[req]), int(batch.req_pool_indices[req])
                if count:
                    rows = slice(start, start + count)
                    out.positions[rows] = torch.arange(prefix, prefix + count)
                    out.verify_cache_loc[rows] = table[slot, prefix:prefix + count]
                    out.verify_ids[start] = draft_block_ids[req, 0]
                    out.verify_ids[start + 1:start + count] = draft_tokens[req, :count - 1]
                    out.window_index[rows] = torch.arange(req * self.stride, req * self.stride + count)
        return out

    def scatter(self, *, compact_logits, compact_hidden, layout):
        bs = layout.verify_lens.numel()
        rows = bs * self.stride
        # A full packed block already has exactly the required layout. Reusing
        # these views also avoids a slower ragged scatter on the sixteen-row tier.
        if layout.verify_lens_cpu is not None and all(n == self.stride for n in layout.verify_lens_cpu):
            return compact_logits[:rows], compact_hidden[:rows]
        key = (compact_logits.device, bs, compact_logits.shape[1], compact_logits.dtype,
               compact_hidden.shape[1], compact_hidden.dtype)
        if key not in self._outputs:
            self._outputs[key] = (
                compact_logits.new_empty((rows, compact_logits.shape[1])),
                compact_hidden.new_empty((rows, compact_hidden.shape[1])),
            )
        logits, hidden = self._outputs[key]
        if compact_logits.is_cuda:
            from .verify_io_kernels import scatter_verify

            scatter_verify(compact_logits, compact_hidden, layout, logits, hidden, self.stride)
        else:
            logits.zero_()
            hidden.zero_()
            for req, count in enumerate(layout.verify_lens.tolist()):
                start = int(layout.qo_indptr_device[req])
                dest = slice(req * self.stride, req * self.stride + count)
                logits[dest] = compact_logits[start:start + count]
                hidden[dest] = compact_hidden[start:start + count]
        return logits, hidden
