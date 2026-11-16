"""Bounded diagnostic snapshots; disabled controls perform no CUDA operations.

Enabled probes synchronize and perturb scheduling. They establish local argmax,
candidate and rank contracts, not production performance or a race-free proof.
"""
import ast
import hashlib
import json
import os
from pathlib import Path


CONTROL_ENV = 'HYBRID_DIVERGENCE_CONTROL'


def settings():
    name = os.environ.get(CONTROL_ENV)
    if not name:
        return None
    value = json.loads(Path(name).read_text())
    return value if value['enabled'] else None


def snapshot(logits):
    import torch
    from sglang.kernels.ops.speculative.dspark.dspark_accept import _row_argmax

    # Only the per-row top eight and finite counts leave the GPU.
    values, ids = torch.topk(logits.float(), 8, dim=-1)
    native = _row_argmax(logits, fused=True)
    reference = logits.argmax(dim=-1)
    finite = torch.isfinite(logits).sum(dim=-1)
    selected = logits[:, [270, 105659, 11499, 7407]].float()
    return dict(shape=list(logits.shape), dtype=str(logits.dtype),
                top_ids=ids.cpu().tolist(), top_logits=values.cpu().tolist(),
                native_argmax=native.cpu().tolist(), torch_argmax=reference.cpu().tolist(),
                finite_per_row=finite.cpu().tolist(),
                probe_token_ids=[270, 105659, 11499, 7407], probe_token_logits=selected.cpu().tolist())


def emit(config, record):
    from sglang.srt.runtime_context import get_parallel

    rank = get_parallel().tp_rank
    record.update(rank=rank, phase=config['phase'], diagnostic_scope='synchronizing observer')
    folder = Path(config['output'])
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f'rank-{rank}.jsonl').open('a') as output:
        output.write(json.dumps(record, allow_nan=True) + '\n')


def capture_accept(prefix_lens, candidates, logits, layout, accept):
    config = settings()
    if config is None:
        return
    emit(config, dict(kind='accept', prefix_lens=prefix_lens.cpu().tolist(),
        candidates=candidates.cpu().tolist(), verify_lens=None if layout is None else layout.verify_lens.cpu().tolist(),
        correct_len=accept.correct_len.cpu().tolist(), bonus=accept.bonus.cpu().tolist(),
        commit_lens=accept.commit_lens.cpu().tolist(), out_tokens=accept.out_tokens.cpu().tolist(),
        logits=snapshot(logits)))


def capture_forward(runner, batch, output):
    config = settings()
    if config is None or runner.is_draft_worker or batch.forward_mode.is_target_verify():
        return
    logits = getattr(output.logits_output, 'next_token_logits', None)
    if logits is None:
        return
    emit(config, dict(kind='target_forward', mode=str(batch.forward_mode),
        seq_lens=batch.seq_lens.cpu().tolist(), input_tail=batch.input_ids[-8:].cpu().tolist(),
        logits=snapshot(logits)))


def instrument(source, receipt):
    root = Path(source)
    files = {}
    paths = {
        'srt/speculative/dspark_components/dspark_verify.py': 'accept',
        'srt/model_executor/model_runner.py': 'forward',
    }
    pending = []
    for relative, kind in paths.items():
        path = root / relative
        old = path.read_text()
        if kind == 'accept':
            start = old.index('    def accept_and_finalize(')
            end = old.index('\n    def ', start + 5)
            body = old[start:end]
            assert body.count('        return build_accept_outs(') == 1
            body = body.replace('        return build_accept_outs(', '        accept = build_accept_outs(', 1)
            body = body.rstrip() + ('\n        from probe_hook import capture_accept\n'
                '        capture_accept(prefix_lens, verify_ids_2d, target_logits, layout, accept)\n'
                '        return accept\n')
        else:
            start = old.index('    def forward(\n')
            end = old.index('\n    def ', start + 5)
            body = old[start:end]
            assert body.count('        return output') == 1
            body = body.replace('        return output', '        from probe_hook import capture_forward\n'
                '        capture_forward(self, forward_batch, output)\n        return output', 1)
        new = old[:start] + body + old[end:]
        ast.parse(new)
        files[relative] = dict(before_sha256=hashlib.sha256(old.encode()).hexdigest(),
                               after_sha256=hashlib.sha256(new.encode()).hexdigest())
        pending.append((path, new))
    for path, value in pending:
        path.write_text(value)
    Path(receipt).write_text(json.dumps(files, indent=2) + '\n')
