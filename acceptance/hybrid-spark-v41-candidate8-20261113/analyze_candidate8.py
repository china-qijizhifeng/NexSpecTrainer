"""Keep timing, actual forward width and token equality as separate gates."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('stage_analysis',
    HERE.parent / 'hybrid-spark-v41-opt-20261113/profile/analyze_profile.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def compare(left, right):
    a, b = ({r['sample_id']: r for r in rows} for rows in (left, right))
    assert a.keys() == b.keys(), 'request populations differ'
    rows = []
    for key in sorted(a):
        assert a[key]['input_ids'] == b[key]['input_ids'], 'frozen prefix differs'
        x, y = a[key]['output_ids'], b[key]['output_ids']
        first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        if first is None and len(x) != len(y):
            first = min(len(x), len(y))
        rows.append(dict(id=key, equal=first is None, first_difference=first,
                         output_tokens=[len(x), len(y)]))
    return dict(equal=sum(r['equal'] for r in rows), requests=len(rows), rows=rows)


def analyze(root):
    result = dict(variants={}, comparisons={}, traces={})
    receipts = {}
    # The experiment can reverse server order. Read the actual launch receipts
    # instead of attributing every run to the original default order.
    summary = root / 'summary.json'
    result['completed_request_variant_order'] = (
        list(json.loads(summary.read_text())['results']) if summary.is_file() else [])
    inputs = root / 'inputs.json'
    samples = {r['id']: r for r in json.loads(inputs.read_text())['samples']} if inputs.is_file() else {}
    for variant in ('fixed16', 'candidate8', 'compact'):
        folder = root / variant
        if not folder.is_dir():
            continue
        bins, all_rows, widths = [], [], Counter()
        for path in sorted(folder.glob('events-bin-*/events-rank-0.json')):
            record = json.loads(path.read_text())
            event = profile.event_summary(path)
            targets = [r.get('target') for r in record['cycles']]
            assert all(t is not None for t in targets), 'missing actual target row observation'
            counts = Counter(t['input_rows'] for t in targets)
            widths.update(counts)
            by_width, cpu_by_width = {}, {}
            for width in counts:
                grouped, cpu_grouped = defaultdict(list), defaultdict(list)
                for row in record['cycles']:
                    if row['target']['input_rows'] == width:
                        for span in row['spans']:
                            grouped[span['name']].append(span['elapsed_ms'])
                            cpu_grouped[span['name']].append(span['cpu_ms'])
                by_width[width] = {name: profile.distribution(values) for name, values in grouped.items()}
                cpu_by_width[width] = {name: profile.distribution(values) for name, values in cpu_grouped.items()}
            rank_summaries = [profile.event_summary(p) for p in sorted(path.parent.glob('events-rank-*.json'))]
            cycle_medians = [r['stages']['cycle']['median_ms'] for r in rank_summaries]
            boundaries = defaultdict(list)
            for row in record['cycles']:
                boundaries[row['request_id']].append(row['index'])
            event.update(bin_index=int(path.parent.name.rsplit('-', 1)[1]),
                         target_rows=dict(counts), all_cuda_graph=all(t['cuda_graph'] for t in targets),
                         by_target_rows=by_width, cpu_by_target_rows=cpu_by_width,
                         ranks=len(rank_summaries),
                         cross_rank_cycle_median_range_ms=[min(cycle_medians), max(cycle_medians)],
                         request_boundaries=[dict(request_id=key, cycles=len(indices),
                             first_capture_index=min(indices), last_capture_index=max(indices))
                             for key, indices in boundaries.items()],
                         slowest_cycle=max(record['cycles'], key=lambda row: next(
                             s['elapsed_ms'] for s in row['spans'] if s['name'] == 'cycle')),
                         verify_fraction_mean=statistics.mean(
                             next(s['elapsed_ms'] for s in r['spans'] if s['name'] == 'verify') /
                             next(s['elapsed_ms'] for s in r['spans'] if s['name'] == 'cycle')
                             for r in record['cycles']))
            bins.append(event)
            all_rows.extend(record['cycles'])
        runs = []
        for phase in ('unobserved', 'unobserved-repeat'):
            path = folder / phase / 'result.json'
            if not path.is_file():
                continue
            payload = json.loads(path.read_text())
            stage = payload['result']['stages']['serving']
            assert stage['complete'] and payload['result']['complete']
            receipts[variant, phase] = payload['requests']
            request_rows = []
            cycle_by_request = {row['request_id']: row for row in (
                json.loads(p.read_text()) for p in (folder / 'verify-cycles').glob('*.json'))}
            all_cycles = []
            for row in payload['requests']:
                meta = row['meta_info']
                seconds = row['duration_seconds']
                verifies = meta['spec_verify_ct']
                telemetry = cycle_by_request[row['request_id']]
                assert len(telemetry['cycles']) == verifies
                assert telemetry['completion_tokens'] == len(row['output_ids'])
                assert telemetry['prefill_tokens'] + sum(c['committed_output_tokens']
                    for c in telemetry['cycles']) == len(row['output_ids'])
                all_cycles.extend(telemetry['cycles'])
                request_rows.append(dict(id=row['sample_id'],
                    ctx_bin=samples.get(row['sample_id'], {}).get('bin'),
                    prompt_tokens=len(row['input_ids']), output_tokens=len(row['output_ids']),
                    duration_seconds=seconds, verify_cycles=verifies,
                    al=len(row['output_ids']) / verifies if verifies else None,
                    output_tokens_per_second=len(row['output_ids']) / seconds,
                    cap_histogram=meta.get('spec_cap_lens_histogram')))
            runs.append(dict(phase=phase, run_id=payload['run_id'],
                             al=stage['overall']['al'], performance=stage['performance'],
                             requests=stage['request_count'], by_sample=request_rows,
                             accepted_draft_histogram=dict(Counter(
                                 c['accepted_draft_tokens'] for c in all_cycles)),
                             cycles_accepting_more_than_seven=sum(
                                 c['accepted_draft_tokens'] > 7 for c in all_cycles),
                             max_committed_output_tokens_per_cycle=max(
                                 c['committed_output_tokens'] for c in all_cycles)))
        traces = {}
        for path in sorted(folder.glob('trace-bin-*/*.trace.json.gz')):
            trace = profile.trace_summary(path)
            recorded = json.loads((path.parent / 'events-rank-0.json').read_text())['cycles']
            assert len(recorded) == trace['cycles'], 'trace/event cycle counts differ'
            retained = recorded[2:-1] if len(recorded) >= 6 else recorded
            trace['observed_target_rows'] = dict(Counter(r['target']['input_rows'] for r in recorded))
            trace['retained_target_rows'] = dict(Counter(r['target']['input_rows'] for r in retained))
            traces[str(path.relative_to(root))] = trace
        result['traces'].update(traces)
        result['variants'][variant] = dict(bins=bins, target_rows=dict(widths),
            cycles=len(all_rows), runs=runs,
            scope='rank-0 current-stream elapsed includes waits and launch gaps')
    pairs = []
    for variant in ('fixed16', 'candidate8', 'compact'):
        pairs.append(((variant, 'unobserved'), (variant, 'unobserved-repeat'), variant + '-repeatability'))
    for phase, suffix in (('unobserved', ''), ('unobserved-repeat', '-repeat')):
        for variant in ('candidate8', 'compact'):
            pairs.append((('fixed16', phase), (variant, phase), 'fixed16-vs-' + variant + suffix))
    for left, right, name in pairs:
        if left in receipts and right in receipts:
            result['comparisons'][name] = compare(receipts[left], receipts[right])
    result['limitations'] = [
        'One frozen prefix per 8K bin; no SWE success measurement.',
        'candidate8 means eight target rows including anchor, at most seven selected draft candidates; MTP remains five.',
        'The calibrated fifteen-token chain is selected identically before truncation; this does not retune its estimator.',
        'Same allocation; server order is recorded; reversing request order does not randomize server order.',
        'Different output trajectories and expert routes confound throughput ratios if equality fails.',
        'Events include dependency waits; kernel category times overlap across streams.',
        'Full-model concurrency 1 only; module tests cover heterogeneous request layouts.']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(variants=list(result['variants']), traces=len(result['traces']),
                         comparisons={k: dict(equal=v['equal'], requests=v['requests'])
                                      for k, v in result['comparisons'].items()})))


if __name__ == '__main__':
    main()
