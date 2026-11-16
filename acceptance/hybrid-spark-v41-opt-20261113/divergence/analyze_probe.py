"""Check observed logits against native acceptance and align repeated requests."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path


def difference(a, b):
    stop = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return None if stop == len(a) == len(b) else stop


def group_records(records):
    groups = []
    for record in records:
        # Final prefill identifies each of the frozen prompts; intermediate
        # chunks are not complete-prompt predictions.
        if record['kind'] == 'target_forward' and record['seq_lens'] in ([6705], [13018]):
            if record['logits']['shape'][0] != 1:
                continue
            groups.append(dict(prompt_tokens=record['seq_lens'][0], prefill=record, steps=[]))
        elif groups:
            groups[-1]['steps'].append(record)
    return groups


def analyze(root):
    results = {}
    identities = {}
    for variant in ['target', 'hybrid']:
        folder = root / variant
        ranks = {}
        contracts = Counter()
        margins = []
        samples = []
        for path in sorted((folder / 'snapshots').glob('rank-*.jsonl')):
            identities[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rank = rows[0]['rank']
            ranks[rank] = group_records(rows)
            for row in rows:
                logits = row['logits']
                contracts['observed_forwards'] += 1
                assert len(logits['native_argmax']) == logits['shape'][0]
                contracts['argmax_rows'] += logits['shape'][0]
                contracts['native_vs_torch_disagreements'] += sum(
                    a != b for a, b in zip(logits['native_argmax'], logits['torch_argmax'], strict=True))
                contracts['nonfinite_values'] += sum(logits['shape'][1] - n for n in logits['finite_per_row'])
                margins.extend(v[0]-v[1] for v in logits['top_logits'] if math.isfinite(v[0]) and math.isfinite(v[1]))
                if row['kind'] != 'accept':
                    continue
                assert len(row['prefix_lens']) == 1
                prediction = logits['torch_argmax']
                candidates = row['candidates'][0]
                cap = len(candidates) if row['verify_lens'] is None else row['verify_lens'][0]
                length = 0
                while length < cap-1 and candidates[length+1] == prediction[length]:
                    length += 1
                contracts['accept_checks'] += 1
                contracts['correct_len_disagreements'] += int(length != row['correct_len'][0])
                contracts['bonus_disagreements'] += int(prediction[length] != row['bonus'][0])
                contracts['commit_len_disagreements'] += int(length+1 != row['commit_lens'][0])
        assert set(ranks) == set(range(8)), sorted(ranks)
        groups = ranks[0]
        for rank, other in ranks.items():
            assert len(other) == len(groups), (variant, rank, len(other), len(groups))
            for a, b in zip(groups, other, strict=True):
                assert a['prompt_tokens'] == b['prompt_tokens']
                assert len(a['steps']) == len(b['steps'])
                for x, y in zip([a['prefill'], *a['steps']], [b['prefill'], *b['steps']], strict=True):
                    contracts['rank_argmax_disagreements'] += int(x['logits']['torch_argmax'] != y['logits']['torch_argmax'])
                    if x['kind'] == 'accept':
                        contracts['rank_candidate_disagreements'] += int(x['candidates'] != y['candidates'])
                        contracts['rank_accept_disagreements'] += int((x['correct_len'], x['bonus']) != (y['correct_len'], y['bonus']))
        for prompt_tokens in [6705, 13018]:
            copies = [g for g in groups if g['prompt_tokens'] == prompt_tokens]
            for ai, bi in itertools.combinations(range(len(copies)), 2):
                a, b = copies[ai], copies[bi]
                # Match a target position and an identical causal candidate
                # prefix, without assuming that future candidate padding is equal.
                by_position = {}
                for label, group in [('a', a), ('b', b)]:
                    if variant == 'hybrid':
                        for step in group['steps']:
                            if step['kind'] != 'accept':
                                continue
                            for j in range(step['correct_len'][0]+1):
                                pos = step['prefix_lens'][0] - prompt_tokens + j + 1
                                by_position.setdefault(pos, {})[label] = (step, j)
                    else:
                        for step in [group['prefill'], *group['steps']]:
                            if step['kind'] != 'target_forward' or len(step['seq_lens']) != 1:
                                continue
                            pos = step['seq_lens'][0] - prompt_tokens
                            by_position.setdefault(pos, {})[label] = (step, 0)
                for pos, pair in sorted(by_position.items()):
                    if set(pair) != {'a', 'b'}:
                        continue
                    (x, j), (y, k) = pair['a'], pair['b']
                    lx, ly = x['logits'], y['logits']
                    if lx['torch_argmax'][j] != ly['torch_argmax'][k]:
                        samples.append(dict(prompt_tokens=prompt_tokens, copies=[ai, bi], position=pos,
                            first_top_ids=lx['top_ids'][j], second_top_ids=ly['top_ids'][k],
                            first_top_logits=lx['top_logits'][j], second_top_logits=ly['top_logits'][k],
                            first_margin=lx['top_logits'][j][0]-lx['top_logits'][j][1],
                            second_margin=ly['top_logits'][k][0]-ly['top_logits'][k][1],
                            first_candidate_prefix=x['candidates'][0][:j+1] if variant=='hybrid' else None,
                            second_candidate_prefix=y['candidates'][0][:k+1] if variant=='hybrid' else None))
                        break
        results[variant] = dict(contracts=dict(contracts), observed_requests=len(groups),
            per_prompt=Counter(g['prompt_tokens'] for g in groups),
            minimum_top2_margin=min(margins) if margins else None,
            first_argmax_differences=samples)
    return dict(results=results, source_sha256=identities,
                limitations=['observed probes synchronize CUDA and can hide timing-dependent failures',
                             'top-8 alone cannot identify the earliest divergent hidden layer',
                             'pairwise predictions after a previous output divergence have different causal prefixes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({name: {k:v for k,v in row.items() if k != 'first_argmax_differences'}
                      for name, row in result['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
