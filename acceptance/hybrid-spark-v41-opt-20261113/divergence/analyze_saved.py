"""Locate first output differences in frozen nsp request and native cycle receipts."""
import hashlib
import itertools
import json
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]


def locate(cycles, output_index):
    start = cycles['prefill_tokens']
    if output_index < start:
        return {'prefill': True}
    for index, row in enumerate(cycles['cycles']):
        count = row['committed_output_tokens']
        if output_index < start + count:
            offset = output_index - start
            return dict(cycle=index, start=start, offset=offset, committed=count,
                        accepted=row['accepted_draft_tokens'],
                        position='bonus' if offset == row['accepted_draft_tokens'] else 'accepted_draft',
                        prior_long_commits=sum(c['committed_output_tokens'] > 6 for c in cycles['cycles'][:index]))
        start += count
    return {'past_end': True}


def main():
    runs, hashes = {}, {}
    for name, variants in [('full-r3', ['before']), ('full-r4', ['before', 'static']),
                           ('full-r5', ['before', 'graph'])]:
        for variant in variants:
            folder = BASE / name / 'artifacts/run/full-model' / variant
            status = json.loads((folder / 'measured-show.stdout').read_text())
            path = folder / 'nsp/runs' / status['id'] / 'attempts/0001/requests.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            cycles = {}
            for path2 in (folder / 'verify-cycles').glob('*.json'):
                data = json.loads(path2.read_text())
                cycles[data['request_id']] = data
            runs[name + '_' + variant] = [(row, cycles[row['request_id']]) for row in rows]
            hashes[str(path.relative_to(BASE))] = hashlib.sha256(path.read_bytes()).hexdigest()
    comparisons = []
    for first, second in itertools.combinations(runs, 2):
        differences = []
        for (a, ac), (b, bc) in zip(runs[first], runs[second], strict=True):
            assert a['sample_id'] == b['sample_id'] and a['input_ids'] == b['input_ids']
            aa, bb = a['output_ids'], b['output_ids']
            stop = next((i for i, (x, y) in enumerate(zip(aa, bb)) if x != y), min(len(aa), len(bb)))
            if stop == len(aa) == len(bb):
                continue
            same_cycles = 0
            for x, y in zip(ac['cycles'], bc['cycles']):
                if x != y:
                    break
                same_cycles += 1
            differences.append(dict(sample_id=a['sample_id'], first_difference=stop,
                first_token=aa[stop] if stop < len(aa) else None,
                second_token=bb[stop] if stop < len(bb) else None,
                first_length=len(aa), second_length=len(bb), first=locate(ac, stop), second=locate(bc, stop),
                identical_initial_cycle_counts=same_cycles))
        comparisons.append(dict(first=first, second=second, requests=18, exact_matches=18-len(differences),
                                differences=differences))
    output = dict(scope='offline replay of saved receipts; cycle counts do not attest equal candidates or KV values',
                  comparisons=comparisons, source_sha256=hashes)
    (Path(__file__).parent / 'saved-analysis.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps([dict(first=r['first'], second=r['second'], exact_matches=r['exact_matches'])
                      for r in comparisons], indent=2))


if __name__ == '__main__':
    main()
