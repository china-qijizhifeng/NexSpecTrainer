"""Reconcile probe predictions with HTTP output before comparing causal prefixes.

Only the first differing output position has an identical emitted history.
Warmup requests remain in reconciliation but are identified separately.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

from analyze_probe import difference, group_records


def trace_group(group, variant):
    prompt = group['prompt_tokens']
    prefill = group['prefill']
    tokens = [prefill['logits']['torch_argmax'][0]]
    positions = {0: (prefill, 0)}
    checks = Counter()
    for step in group['steps']:
        if variant == 'hybrid':
            if step['kind'] != 'accept':
                continue
            start = step['prefix_lens'][0] - prompt + 1
            assert start == len(tokens), (variant, start, len(tokens))
            candidates = step['candidates'][0]
            checks['anchor_checks'] += 1
            checks['anchor_disagreements'] += int(candidates[0] != tokens[-1])
            count = step['correct_len'][0]
            expected = candidates[1:count + 1] + [step['bonus'][0]]
            actual = step['out_tokens'][0][:count + 1]
            checks['assembly_checks'] += 1
            checks['assembly_disagreements'] += int(actual != expected)
            checks['committed_argmax_disagreements'] += sum(
                a != b for a, b in zip(actual, step['logits']['torch_argmax'], strict=False))
        else:
            if step['kind'] != 'target_forward' or len(step['seq_lens']) != 1:
                continue
            start = step['seq_lens'][0] - prompt
            # Intermediate prefill chunks of the next request can appear before
            # its complete-prompt marker. They do not emit tokens.
            if (start <= 0 or step['logits']['shape'][0] != 1
                    or len(step['input_tail']) != 1):
                continue
            assert start == len(tokens), (variant, start, len(tokens))
            checks['decode_input_checks'] += 1
            checks['decode_input_disagreements'] += int(step['input_tail'][-1] != tokens[-1])
            actual = [step['logits']['torch_argmax'][0]]
        for offset in range(len(actual)):
            positions[start + offset] = (step, offset)
        tokens.extend(actual)
    return dict(tokens=tokens, positions=positions, checks=checks)


def describe(trace, position):
    step, row = trace['positions'][position]
    logits = step['logits']
    result = dict(kind=step['kind'], row=row, argmax=logits['torch_argmax'][row],
        top_ids=logits['top_ids'][row], top_logits=logits['top_logits'][row],
        top2_margin=logits['top_logits'][row][0] - logits['top_logits'][row][1])
    if 'probe_token_ids' in logits:
        result['probe_logits'] = dict(zip(map(str, logits['probe_token_ids']), logits['probe_token_logits'][row]))
    if step['kind'] == 'accept':
        result.update(prefix_lens=step['prefix_lens'][0],
            verify_len=None if step['verify_lens'] is None else step['verify_lens'][0],
            candidates=step['candidates'][0], correct_len=step['correct_len'][0],
            commit_len=step['commit_lens'][0],
            output_role='bonus' if row == step['correct_len'][0] else 'accepted_draft')
    return result


def compare(first, second):
    a, b = first['tokens'], second['tokens']
    position = difference(a, b)
    if position is None:
        return dict(exact=True, tokens=len(a))
    result = dict(exact=False, first_difference=position,
                  identical_output_prefix_tokens=position,
                  first_length=len(a), second_length=len(b))
    if position < min(len(a), len(b)):
        assert a[:position] == b[:position]
        result.update(first=describe(first, position), second=describe(second, position))
        x, ix = first['positions'][position]
        y, iy = second['positions'][position]
        if x['kind'] == y['kind'] == 'accept':
            result['same_verify_inputs'] = dict(
                candidates=x['candidates'] == y['candidates'],
                prefix_lens=x['prefix_lens'] == y['prefix_lens'],
                verify_lens=x['verify_lens'] == y['verify_lens'], row=ix == iy)
    return result


def read_rows(folder, phase):
    status = json.loads((folder / phase / 'measured-show.stdout').read_text())
    attempt = folder / 'nsp/runs' / status['id'] / 'attempts/0001'
    rows = [json.loads(line) for line in (attempt / 'warmup.jsonl').read_text().splitlines()]
    rows += [json.loads(line) for line in (attempt / 'requests.jsonl').read_text().splitlines()]
    return status, rows, attempt


def analyze(root):
    root = Path(root)
    results, hashes, measured = {}, {}, {}
    for variant in ['target', 'hybrid']:
        folder = root / variant
        checks = Counter()
        snapshots = folder / 'snapshots/rank-0.jsonl'
        hashes[str(snapshots.relative_to(root))] = hashlib.sha256(snapshots.read_bytes()).hexdigest()
        groups = group_records([json.loads(line) for line in snapshots.read_text().splitlines()])
        status, rows, attempt = read_rows(folder, 'observed')
        assert status['state'] == 'succeeded'
        assert len(groups) == len(rows), (variant, len(groups), len(rows))
        traces = []
        for index, (group, row) in enumerate(zip(groups, rows, strict=True)):
            assert group['prompt_tokens'] == len(row['input_ids'])
            trace = trace_group(group, variant)
            trace.update(sample_id=row['sample_id'], phase=row['phase'], prompt_tokens=len(row['input_ids']))
            # Final speculative output may be truncated by EOS/output budget.
            output = row['output_ids']
            checks.update(trace['checks'])
            checks['http_output_checks'] += 1
            checks['http_output_disagreements'] += int(trace['tokens'][:len(output)] != output)
            assert len(trace['tokens']) >= len(output)
            trace['tokens'] = trace['tokens'][:len(output)]
            traces.append(trace)
        for name in ['warmup.jsonl', 'requests.jsonl']:
            path = attempt / name
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        for phase in ['unobserved', 'observed']:
            phase_status, phase_rows, _ = read_rows(folder, phase)
            measured[variant, phase] = [r for r in phase_rows if r['phase'] == 'measure']
            assert phase_status['state'] == 'succeeded'
        measured_traces = [t for t in traces if t['phase'] == 'measure']
        pairs = []
        for a, b in itertools.combinations(measured_traces, 2):
            if a['prompt_tokens'] != b['prompt_tokens']:
                continue
            pairs.append(dict(first_sample=a['sample_id'], second_sample=b['sample_id'],
                prompt_tokens=a['prompt_tokens'], **compare(a, b)))
        results[variant] = dict(checks=dict(checks), observed_requests=len(traces),
            observed_repeated_pairs=pairs,
            prefill_top8={str(n): [dict(ids=g['prefill']['logits']['top_ids'][0],
                logits=g['prefill']['logits']['top_logits'][0]) for g, r in zip(groups, rows, strict=True)
                if g['prompt_tokens'] == n and r['phase'] == 'measure'] for n in [6705, 13018]},
            sampling_seeds={phase: sorted({r['sampling']['seed'] for r in measured[variant, phase]})
                            for phase in ['unobserved', 'observed']})
        results[variant]['_traces'] = measured_traces
    cross = []
    for a, b in zip(results['target']['_traces'], results['hybrid']['_traces'], strict=True):
        assert a['sample_id'] == b['sample_id'] and a['prompt_tokens'] == b['prompt_tokens']
        cross.append(dict(sample_id=a['sample_id'], prompt_tokens=a['prompt_tokens'], **compare(a, b)))
    for value in results.values():
        del value['_traces']
    return dict(results=results, observed_target_vs_hybrid=cross, source_sha256=hashes,
        limitations=['Synchronizing probes can perturb execution timing.',
            'Only rank zero is reconciled here; analyze_probe checks all eight ranks.',
            'The model forward/KV/backend cause is not identified by final logits alone.',
            'nsp uses seed + request index; T=0 repeats do not all have the same request seed.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v['checks'] for k, v in result['results'].items()}, indent=2))
