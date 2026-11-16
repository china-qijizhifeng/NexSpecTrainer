"""Trace one long pre-measurement request; restore methods before measurement."""
import json
import os
from pathlib import Path
import time
import weakref

import torch


def install(runtime_type):
    propose, cap = runtime_type.propose, runtime_type.cap_layout

    def traced_propose(self, batch, *args, **kwargs):
        if not self.config.lookahead_verify:
            self.propose = propose.__get__(self)
            self.cap_layout = cap.__get__(self)
            return propose(self, batch, *args, **kwargs)
        req = batch.reqs[0] if len(batch.reqs) == 1 else None
        if req is not None and req.sampling_params.max_new_tokens == 512:
            if not hasattr(self, '_probe_owner'):
                self._probe_owner = weakref.ref(req)
                folder = Path(os.environ['SGLANG_DSPARK_HYBRID_CONFIG']).parent
                self._probe_log = (folder / f'probe-trace-rank-{torch.distributed.get_rank()}.jsonl').open('x')
            elif self._probe_owner() is not req:
                self._probe_log.write(json.dumps(dict(event='restored-before-measurement',
                    request_id=req.rid, time=time.monotonic())) + '\n')
                self._probe_log.close()
                self.propose = propose.__get__(self)
                self.cap_layout = cap.__get__(self)
                return propose(self, batch, *args, **kwargs)
        if hasattr(self, '_probe_log'):
            self._probe_log.write(json.dumps(dict(event='proposal', cycle=self._lookahead_cycle,
                key=self._lookahead_key(req), hint=self._lookahead_hint,
                cached=self._matches_lookahead(req), output_tokens=len(req.output_ids),
                time=time.monotonic())) + '\n')
            self._probe_log.flush()
        return propose(self, batch, *args, **kwargs)

    def traced_cap(self, *args, **kwargs):
        layout = cap(self, *args, **kwargs)
        if hasattr(self, '_probe_log'):
            self._probe_log.write(json.dumps(dict(event='graph', cycle=self._lookahead_cycle,
                rows=layout.graph_num_tokens, status=self.lookahead_status,
                time=time.monotonic())) + '\n')
            self._probe_log.flush()
            torch._assert_async(torch.all(layout.verify_lens <= layout.graph_num_tokens),
                'lookahead selected fewer graph rows than the live verify cap')
        return layout

    runtime_type.propose, runtime_type.cap_layout = traced_propose, traced_cap
