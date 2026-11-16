"""Diagnostic-only TP decisions, exported outside decode or at watchdog."""
import atexit
from collections import deque
import json
import os
from pathlib import Path
import weakref

import torch


def install(runtime_type):
    runtimes = weakref.WeakSet()
    propose, cap = runtime_type.propose, runtime_type.cap_layout

    def flush():
        for runtime in runtimes:
            rows = list(runtime._decision_trace)
            folder = Path(os.environ['SGLANG_DSPARK_HYBRID_CONFIG']).parent
            (folder / f'decision-trace-rank-{torch.distributed.get_rank()}.json').write_text(
                json.dumps(rows, indent=2) + '\n')

    # Server-info requests execute on every scheduler rank. Export here after
    # the diagnostic eval, since scheduler SIGTERM does not run Python atexit.
    from sglang.srt.speculative.dspark_components.dspark_observability import DsparkStepObservers
    original_info = DsparkStepObservers.dump_info_records

    def dump_info(self):
        flush()
        return original_info(self)

    DsparkStepObservers.dump_info_records = dump_info

    from sglang.srt.utils import watchdog
    original_dump = watchdog.pyspy_dump_schedulers

    def dump(*args, **kwargs):
        flush()
        return original_dump(*args, **kwargs)

    watchdog.pyspy_dump_schedulers = dump
    atexit.register(flush)

    def traced_propose(self, batch, *args, **kwargs):
        if not hasattr(self, '_decision_trace'):
            self._decision_trace = deque(maxlen=4096)
            runtimes.add(self)
        req = batch.reqs[0]
        self._decision_trace.append(dict(event='proposal', cycle=self._lookahead_cycle,
            request_id=req.rid, key=self._lookahead_key(req), hint=self._lookahead_hint,
            cached=self._matches_lookahead(req), output_tokens=len(req.output_ids),
            budget=kwargs.get('planned_budget'), price=kwargs.get('slot_price')))
        return propose(self, batch, *args, **kwargs)

    def traced_cap(self, layout, *args, **kwargs):
        result = cap(self, layout, *args, **kwargs)
        self._decision_trace.append(dict(event='graph', cycle=self._lookahead_cycle,
            original=layout.graph_num_tokens if layout is not None else None,
            rows=result.graph_num_tokens, status=self.lookahead_status,
            budget=kwargs.get('budget')))
        return result

    runtime_type.propose, runtime_type.cap_layout = traced_propose, traced_cap
