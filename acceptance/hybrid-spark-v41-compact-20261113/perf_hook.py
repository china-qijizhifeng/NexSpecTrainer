"""Bounded, run-private stage profiling; no per-stage device synchronization.

CUDA events measure current-stream elapsed time, including waits and launch
gaps. They are not kernel-active time. Trace mode records CPU/CUDA on TP rank 0;
all ranks retain event timings. Instrumentation is inactive during graph capture.
"""
import ast
from contextlib import contextmanager, nullcontext
import functools
import hashlib
import json
import os
from pathlib import Path
import time

CONTROL_ENV = 'HYBRID_PERF_CONTROL'
_state = None


class Capture:
    def __init__(self):
        from sglang.srt.runtime_context import get_parallel
        self.rank = get_parallel().tp_rank
        self.path = Path(os.environ[CONTROL_ENV])
        self.mtime = None
        self.config = {'mode': 'off'}
        self.count = 0
        self.rows = []
        self.active = False
        self.profiler = None
        self.current = None
        self.finished = False

    def refresh(self):
        mtime = self.path.stat().st_mtime_ns
        if mtime == self.mtime:
            return
        self.flush()
        self.config = json.loads(self.path.read_text())
        self.mtime, self.count, self.rows, self.finished = mtime, 0, [], False

    def flush(self):
        if not self.rows and self.profiler is None:
            return
        import torch
        torch.cuda.synchronize()
        folder = Path(self.config['output'])
        folder.mkdir(parents=True, exist_ok=True)
        result = []
        for row in self.rows:
            origin = row['spans'][0]['start']
            spans = [dict(name=s['name'], cpu_ms=s['cpu_ms'],
                          start_ms=origin.elapsed_time(s['start']),
                          elapsed_ms=s['start'].elapsed_time(s['end'])) for s in row['spans']]
            result.append(dict(index=row['index'], request_id=row['request_id'],
                               prompt_tokens=row['prompt_tokens'], target=row.get('target'), spans=spans))
        data = dict(rank=self.rank, mode=self.config['mode'], cycles=result,
                    definition='current-stream elapsed; includes waits/launch gaps; nested spans overlap')
        (folder / f'events-rank-{self.rank}.json').write_text(json.dumps(data, indent=2) + '\n')
        if self.profiler is not None:
            self.profiler.stop()
            self.profiler.export_chrome_trace(str(folder / 'rank-0.trace.json.gz'))
            self.profiler = None
        self.rows = []
        self.finished = True


@contextmanager
def span(name):
    state = _state
    if state is None or not state.active:
        yield
        return
    import torch
    item = dict(name=name, start=torch.cuda.Event(enable_timing=True),
                end=torch.cuda.Event(enable_timing=True))
    state.current['spans'].append(item)
    item['start'].record()
    started = time.perf_counter()
    annotation = torch.profiler.record_function('HS/' + name) if state.profiler else nullcontext()
    try:
        with annotation:
            yield
    finally:
        item['cpu_ms'] = (time.perf_counter() - started) * 1000
        item['end'].record()


def stage(name):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with span(name):
                result = function(*args, **kwargs)
            if name == 'verify_forward' and _state is not None and _state.active:
                _state.current['target'] = dict(
                    input_rows=kwargs['verify_input'].draft_token.numel(),
                    cuda_graph=bool(result.can_run_cuda_graph))
            return result
        return wrapped
    return decorate


def cycle(function):
    @functools.wraps(function)
    def wrapped(self, batch, *args, **kwargs):
        global _state
        if CONTROL_ENV not in os.environ:
            return function(self, batch, *args, **kwargs)
        if _state is None:
            _state = Capture()
        state = _state
        state.refresh()
        config = state.config
        if config['mode'] == 'off' or state.finished or batch.forward_mode.is_idle():
            return function(self, batch, *args, **kwargs)
        state.count += 1
        if state.count <= config.get('warmup', 8):
            return function(self, batch, *args, **kwargs)
        if config['mode'] == 'trace' and state.rank == 0 and state.profiler is None:
            import torch
            state.profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                with_stack=False, record_shapes=False)
            state.profiler.start()
        state.current = dict(index=state.count, request_id=batch.reqs[0].rid,
                             prompt_tokens=len(batch.reqs[0].origin_input_ids), spans=[])
        state.active = True
        try:
            with span('cycle'):
                result = function(self, batch, *args, **kwargs)
            state.rows.append(state.current)
        finally:
            state.active = False
        if len(state.rows) >= config['samples']:
            state.flush()
        return result
    return wrapped


def instrument(sglang, trainer, receipt):
    """Add decorators and call spans using AST locations, retaining source text."""
    changes = []
    methods = {
        'srt/speculative/dspark_components/dspark_worker_v2.py': {
            ('DSparkWorkerV2', '_forward_decode'): 'cycle'},
        'srt/speculative/dspark_components/dspark_draft.py': {
            ('DraftBlockProposer', 'propose'): 'draft',
            ('DraftBlockProposer', '_run_forward'): 'draft_forward'},
        'srt/speculative/dspark_components/dspark_verify.py': {
            ('TargetVerifyExecutor', 'run_non_compact'): 'verify',
            ('TargetVerifyExecutor', 'run_compact'): 'verify',
            ('TargetVerifyExecutor', '_forward_prepared_verify'): 'verify_forward',
            ('TargetVerifyExecutor', 'accept_and_finalize'): 'accept',
            ('TargetVerifyExecutor', 'commit_hidden'): 'hidden_commit'},
    }
    paths = [(Path(sglang) / key, value) for key, value in methods.items()]
    paths.append((Path(trainer) / 'specforge/hybrid/sglang_runtime.py', {
        ('HybridRuntime', 'propose'): 'hybrid_proposal',
        ('HybridRuntime', 'cap_layout'): 'hybrid_layout',
        ('HybridRuntime', 'commit'): 'hybrid_commit'}))
    for path, selections in paths:
        before = path.read_text()
        tree = ast.parse(before)
        lines = before.splitlines(keepends=True)
        inserts, found = [], set()
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            for method in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
                key = (cls.name, method.name)
                if key in selections:
                    name = selections[key]
                    decorator = '@cycle' if name == 'cycle' else f'@stage({name!r})'
                    inserts.append((method.lineno - 1, method.lineno - 1, '    ' + decorator + '\n'))
                    found.add(key)
                calls = {'update_after_verify': 'engram_commit'} if method.name == '_forward_decode' else {}
                if cls.name == 'TargetVerifyExecutor' and method.name == '_forward_prepared_verify':
                    calls = {'prepare_for_verify': 'verify_prepare', 'forward_batch_generation': 'target_forward'}
                for node in ast.walk(method):
                    if not isinstance(node, (ast.Assign, ast.Expr)):
                        continue
                    call = node.value
                    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                        continue
                    if call.func.attr not in calls:
                        continue
                    indent = ' ' * node.col_offset
                    body = ''.join('    ' + line for line in lines[node.lineno - 1:node.end_lineno])
                    inserts.append((node.lineno - 1, node.end_lineno,
                                    indent + f'with span({calls[call.func.attr]!r}):\n' + body))
        if found != set(selections):
            raise ValueError(f'profile method anchors drifted: {path}: {found}')
        for start, end, text in sorted(inserts, reverse=True):
            lines[start:end] = [text]
        # Imports must follow future imports.
        position = max((n.end_lineno for n in tree.body if isinstance(n, ast.ImportFrom)
                        and n.module == '__future__'), default=0)
        lines.insert(position, 'from perf_hook import cycle, stage, span\n')
        after = ''.join(lines)
        ast.parse(after)
        path.write_text(after)
        changes.append(dict(path=str(path), before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                            after_sha256=hashlib.sha256(after.encode()).hexdigest(), annotations=len(inserts)))
    Path(receipt).write_text(json.dumps(changes, indent=2) + '\n')
