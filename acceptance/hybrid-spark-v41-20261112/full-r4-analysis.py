"""Summarize immutable full-run receipts without changing their acceptance gates."""
import hashlib
import itertools
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / 'full-r4-artifacts'
FULL = ARTIFACTS / 'full-model'

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()

runs = {}
for path in sorted((FULL / 'nsp/runs').glob('*/run.json')):
    record = read(path)
    attempt = path.parent / 'attempts' / f'{record["attempt"]:04d}'
    status = read(attempt / 'status.json')
    runs[record['name']] = dict(id=record['id'], kind=record['kind'], state=status['state'],
        exit_code=status.get('exit_code'), error=status.get('error'), path=str(path.parent))
    if (attempt / 'requests.jsonl').exists():
        runs[record['name']]['requests'] = rows(attempt / 'requests.jsonl')

prompts = {row['id']: row for row in rows(FULL / 'measured-prompts.jsonl')}
variant_data = {}
for variant in ['target', 'dspark', 'hybrid']:
    record = runs.get(variant + '-measured')
    if record and record.get('requests'):
        variant_data[variant] = {row['sample_id']: row for row in record['requests']}

comparisons = {}
for left, right in itertools.combinations(variant_data, 2):
    a, b = variant_data[left], variant_data[right]
    assert a.keys() == b.keys(), 'primary variants have different request IDs'
    suites = {}
    differences = []
    for sample_id in a:
        assert a[sample_id]['input_ids'] == b[sample_id]['input_ids'] == prompts[sample_id]['input_ids']
        x, y = a[sample_id]['output_ids'], b[sample_id]['output_ids']
        suite = prompts[sample_id]['suite']
        count = suites.setdefault(suite, dict(equal=0, total=0))
        count['total'] += 1
        count['equal'] += x == y
        if x != y:
            first = next((index for index, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
            differences.append(dict(sample_id=sample_id, first_divergence=first,
                left_length=len(x), right_length=len(y), left_tail=x[first:], right_tail=y[first:]))
    comparisons[left + '-vs-' + right] = dict(equal=not differences, requests=len(a), suites=suites, differences=differences)

diagnostics = {}
for variant in variant_data:
    path = FULL / variant / 'diagnostics/summary.json'
    if not path.exists():
        continue
    d = read(path)
    original = [row['output_ids'] for row in d['receipts']['original']]
    prefix = [row['output_ids'] for row in d['receipts']['fixed-prefix']]
    primary = variant_data[variant]['reasoning-no-match']['output_ids']
    diagnostics[variant] = dict(original_repeatable=d['original_repeatable'], prefix_repeatable=d['prefix_repeatable'],
        original_outputs=original, prefix_outputs=prefix, primary_reasoning_output=primary,
        original_matches_primary=[value == primary for value in original],
        fixed_prefix_input_sha256=digest(d['receipts']['fixed-prefix'][0]['input_ids']),
        fixed_prefix_input_tokens=len(d['receipts']['fixed-prefix'][0]['input_ids']))

main_summary = read(FULL / 'summary.json') if (FULL / 'summary.json').exists() else None
long_commits = read(FULL / 'long-commits.json') if (FULL / 'long-commits.json').exists() else None
report = dict(run_uuid=read(ARTIFACTS / 'run.json')['uuid'], source_commit='d834b94fef28086490c7c62e3ee5cfc250fcf45d',
    gate_passed=bool(main_summary and main_summary['passed']), main_summary=main_summary,
    nsp_runs={name: {key: value for key, value in record.items() if key != 'requests'} for name, record in runs.items()},
    comparisons=comparisons, diagnostics=diagnostics,
    long_commits=dict(total_cycles=long_commits['total_cycles'],
        beyond_mtp_commits=len(long_commits['beyond_mtp_commits']),
        followed_by_decode=len(long_commits['long_commits_followed_by_decode']),
        maximum=max((row['committed_output_tokens'] for row in long_commits['beyond_mtp_commits']), default=None)) if long_commits else None,
    claim_limit='Serial or prefix repeatability does not establish a logit margin, numerical parity, or output equivalence. Performance is interpreted only after correctness.')
(BASE / 'full-r4-analysis.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: report[key] for key in ['run_uuid', 'gate_passed', 'comparisons', 'long_commits']}, indent=2))
print('diagnostic variants', list(diagnostics))
