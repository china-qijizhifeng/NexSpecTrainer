"""Analyze measured decode work in recorded server order; no output-equality gate."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('profile_analysis',
    HERE.parent / 'hybrid-spark-v41-opt-20261113/profile/analyze_profile.py')
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
PHASES = ('unobserved', 'unobserved-repeat', 'unobserved-third')


def read(path):
    return json.loads(path.read_text())


def measured_cycles(folder, label, events):
    """Join event indices to actual emitted-token deltas, including continuation requests."""
    requests = {}
    phases = [folder / label] + sorted(folder.glob(label + '-continue-*'),
        key=lambda path: int(path.name.rsplit('-', 1)[1]))
    for phase in phases:
        for row in read(phase / 'result.json')['requests']:
            rid = row['request_id']
            path = folder / 'verify-cycles' / (hashlib.sha256(rid.encode()).hexdigest() + '.json')
            native = read(path)
            assert native['request_id'] == rid
            assert native['spec_verify_ct'] == row['meta_info']['spec_verify_ct'] == len(native['cycles'])
            assert native['prefill_tokens'] + sum(c['committed_output_tokens'] for c in native['cycles']) == row['completion_tokens']
            requests[rid] = native['cycles']
    joined, current, offset, previous_index = [], next(iter(requests)), 0, None
    for event in events:
        rid = event['request_id']
        if rid != current:
            # The overlap scheduler may already have launched one more forward
            # when EOS is processed. Native committed-cycle counts omit it.
            # Event indices remain contiguous across continuation requests.
            assert previous_index is not None and event['index'] == previous_index + 1
            assert list(requests).index(rid) == list(requests).index(current) + 1
            current, offset = rid, previous_index
        native = requests[rid]
        cycle_index = event['index'] - offset - 1
        assert 0 <= cycle_index <= len(native), 'capture index does not identify a native cycle'
        if cycle_index == len(native):
            delta = dict(cycle_id=cycle_index, committed_output_tokens=0, discarded_overlap_forward=True)
        else:
            delta = native[cycle_index]
            assert delta['cycle_id'] == cycle_index
        joined.append(dict(event, **delta))
        previous_index = event['index']
    return joined


def decode_summary(cycles):
    tokens = sum(row['committed_output_tokens'] for row in cycles)
    elapsed = sum(next(span['elapsed_ms'] for span in row['spans'] if span['name'] == 'cycle') for row in cycles)
    widths = Counter(row['target']['input_rows'] for row in cycles)
    return dict(cycles=len(cycles), output_tokens=tokens, cycle_sum_ms=elapsed,
        discarded_overlap_forwards=sum(row.get('discarded_overlap_forward', False) for row in cycles),
        al=tokens / len(cycles) if cycles else None,
        tokens_per_second=1000 * tokens / elapsed if elapsed else None,
        target_rows=dict(widths),
        mean_target_rows=sum(width * count for width, count in widths.items()) / len(cycles) if cycles else None,
        all_cuda_graph=all(row['target']['cuda_graph'] for row in cycles))


def scheduler_intervals(folder):
    """Recover unprofiled interior cadence from serial, per-step native logs."""
    info = read(folder / 'server-info.json')
    assert info['max_running_requests'] == info['decode_log_interval'] == 1
    groups = []
    for line in (folder / 'server.log').read_text().splitlines():
        if 'Prefill batch,' in line:
            if not groups or groups[-1]['decode']:
                groups.append(dict(prompt_tokens=0, decode=[]))
            assert int(re.search(r'#cached-token: (\d+)', line)[1]) == 0
            groups[-1]['prompt_tokens'] += int(re.search(r'#new-token: (\d+)', line)[1])
        elif 'Decode batch,' in line:
            assert groups and int(re.search(r'#running-req: (\d+)', line)[1]) == 1
            tokens = float(re.search(r'accept len: ([0-9.]+)', line)[1])
            rate = float(re.search(r'gen throughput \(token/s\): ([0-9.]+)', line)[1])
            assert tokens.is_integer() and tokens > 0 and rate > 0
            groups[-1]['decode'].append(dict(tokens=int(tokens), interval_ms=1000 * tokens / rate,
                                             cuda_graph='cuda graph: True' in line))
    phases = []
    for path in folder.glob('*/result.json'):
        payload = read(path)
        run = read(folder / 'nsp/runs' / payload['run_id'] / 'run.json')
        phases.append((run['created_at'], path.parent.name, payload['requests']))
    ordered = [(phase, row) for _, phase, rows in sorted(phases) for row in rows]
    # The server's own three-token warmup precedes the recorded nsp requests.
    assert len(groups) == len(ordered) + 1 and groups[0]['prompt_tokens'] == 3
    selected = []
    for (phase, row), group in zip(ordered, groups[1:], strict=True):
        assert group['prompt_tokens'] == len(row['input_ids'])
        extra = len(group['decode']) - row['meta_info']['spec_verify_ct']
        assert extra in (0, 1), 'unexpected scheduler/native request boundary'
        if phase in PHASES:
            inner = group['decode'][1:-1]
            assert inner and all(item['cuda_graph'] for item in inner)
            selected.extend(dict(item, sample_id=row['sample_id']) for item in inner)
    return selected


def scheduler_summary(intervals):
    elapsed = sum(row['interval_ms'] for row in intervals)
    tokens = sum(row['tokens'] for row in intervals)
    return dict(interior_logs=len(intervals), logged_tokens=tokens, interval_sum_ms=elapsed,
        interval_ms=profile.distribution([row['interval_ms'] for row in intervals]),
        logged_tokens_per_second=1000 * tokens / elapsed,
        scope='rounded scheduler-log estimate; first/last log per request excluded; no CUDA instrumentation')


def analyze(root):
    inputs, summary = read(root / 'inputs.json'), read(root / 'summary.json')
    samples = {row['id']: row for row in inputs['samples']}
    output = dict(server_order=summary['server_order'], numerical_equivalence_tested=False,
                  variants={}, groups={}, comparisons={}, traces={})
    frozen_inputs, cycles_by_variant, scheduler_by_variant = {}, {}, {}
    for variant in summary['server_order']:
        folder = root / variant
        bins, all_cycles = [], []
        for path in sorted(folder.glob('events-bin-*/events-rank-0.json')):
            record = read(path)
            cycles = measured_cycles(folder, path.parent.name, record['cycles'])
            event = profile.event_summary(path)
            by_width = {}
            for width in sorted({row['target']['input_rows'] for row in cycles}):
                selected = [row for row in cycles if row['target']['input_rows'] == width]
                stages, cpu = defaultdict(list), defaultdict(list)
                for row in selected:
                    for span in row['spans']:
                        stages[span['name']].append(span['elapsed_ms'])
                        cpu[span['name']].append(span['cpu_ms'])
                by_width[width] = dict(decode=decode_summary(selected),
                    stages={key: profile.distribution(value) for key, value in stages.items()},
                    cpu={key: profile.distribution(value) for key, value in cpu.items()})
            rank_medians = [profile.event_summary(p)['stages']['cycle']['median_ms']
                            for p in sorted(path.parent.glob('events-rank-*.json'))]
            event.update(bin_index=int(path.parent.name.rsplit('-', 1)[1]),
                decode=decode_summary(cycles), by_target_rows=by_width, ranks=len(rank_medians),
                cross_rank_cycle_median_range_ms=[min(rank_medians), max(rank_medians)],
                verify_fraction_mean=statistics.mean(
                    next(s['elapsed_ms'] for s in row['spans'] if s['name'] == 'verify') /
                    next(s['elapsed_ms'] for s in row['spans'] if s['name'] == 'cycle') for row in cycles))
            bins.append(event)
            all_cycles.extend(dict(row, bin_index=event['bin_index']) for row in cycles)
        runs = []
        for phase in PHASES:
            path = folder / phase / 'result.json'
            if not path.is_file():
                continue
            payload = read(path)
            stage = payload['result']['stages']['serving']
            assert stage['complete'] and payload['result']['complete']
            requests = []
            for row in payload['requests']:
                key = row['sample_id']
                # Compare only the input population. Output equality is outside this experiment.
                if key in frozen_inputs:
                    assert frozen_inputs[key] == row['input_ids']
                else:
                    frozen_inputs[key] = row['input_ids']
                verifies, tokens = row['meta_info']['spec_verify_ct'], row['completion_tokens']
                requests.append(dict(id=key, ctx_bin=samples[key]['bin'], prompt_tokens=len(row['input_ids']),
                    output_tokens=tokens, verify_cycles=verifies, al=tokens / verifies if verifies else None,
                    duration_seconds=row['duration_seconds'],
                    cap_histogram=row['meta_info'].get('spec_cap_lens_histogram')))
            assert {row['id'] for row in requests} == samples.keys()
            runs.append(dict(phase=phase, run_id=payload['run_id'], al=stage['overall']['al'],
                             performance=stage['performance'], requests=requests))
        for path in sorted(folder.glob('trace-bin-*/*.trace.json.gz')):
            trace = profile.trace_summary(path)
            recorded = read(path.parent / 'events-rank-0.json')['cycles']
            assert len(recorded) == trace['cycles']
            trace['observed_target_rows'] = dict(Counter(row['target']['input_rows'] for row in recorded))
            output['traces'][str(path.relative_to(root))] = trace
        cadence = scheduler_intervals(folder)
        output['variants'][variant] = dict(bins=bins, runs=runs, decode=decode_summary(all_cycles),
                                          unprofiled_scheduler=scheduler_summary(cadence))
        cycles_by_variant[variant] = all_cycles
        scheduler_by_variant[variant] = cadence
    for group in ('dspark', 'reference', 'lookahead'):
        variants = [key for key in output['variants'] if key.startswith(group)]
        if not variants:
            continue
        cycles = [row for key in variants for row in cycles_by_variant[key]]
        runs = [run for key in variants for run in output['variants'][key]['runs']]
        tokens = sum(run['performance']['completion_tokens'] for run in runs)
        seconds = sum(run['performance']['wall_seconds'] for run in runs)
        cadence = [row for key in variants for row in scheduler_by_variant[key]]
        output['groups'][group] = dict(variants=variants, decode=decode_summary(cycles),
            by_bin={index: decode_summary([row for row in cycles if row['bin_index'] == index])
                    for index in sorted({row['bin_index'] for row in cycles})},
            unprofiled_scheduler=scheduler_summary(cadence),
            unprofiled_scheduler_by_bin={index: scheduler_summary([row for row in cadence
                if samples[row['sample_id']]['bin']['lower'] // 8192 == index])
                for index in sorted({sample['bin']['lower'] // 8192 for sample in samples.values()})},
            unprofiled=dict(runs=len(runs), completion_tokens=tokens, wall_seconds=seconds,
                pooled_tokens_per_second=tokens / seconds if seconds else None,
                per_run_tokens_per_second=[run['performance']['output_tokens_per_second'] for run in runs]))
    baseline = 'reference' if 'reference' in output['groups'] else 'dspark'
    if output['groups'].keys() >= {baseline, 'lookahead'}:
        base, new = (output['groups'][key] for key in (baseline, 'lookahead'))
        output['comparisons']['lookahead_over_' + baseline] = dict(
            decode_ratio=new['decode']['tokens_per_second'] / base['decode']['tokens_per_second'],
            unprofiled_scheduler_ratio=(new['unprofiled_scheduler']['logged_tokens_per_second'] /
                                        base['unprofiled_scheduler']['logged_tokens_per_second']),
            e2e_ratio=new['unprofiled']['pooled_tokens_per_second'] / base['unprofiled']['pooled_tokens_per_second'],
            by_bin={key: new['by_bin'][key]['tokens_per_second'] / base['by_bin'][key]['tokens_per_second']
                    for key in base['by_bin'].keys() & new['by_bin'].keys()})
    output['limitations'] = [
        'One frozen DeNovoSWE prefix per 8K bin, concurrency 1, max 256 output tokens; no SWE success measurement.',
        'Decode uses emitted tokens joined to those exact event-timed cycles; end-to-end throughput includes prefill.',
        'Unprofiled scheduler estimates use rounded per-step native logs and exclude request-boundary logs; they are separate from event-cycle decode measurements.',
        'Server order is recorded; three request repeats do not remove variation in generations, expert routes or server-order bias.',
        'Event spans include dependency waits and launch gaps; nested spans and cross-stream categories overlap.',
        'No shadow differential or cross-run output equality was requested; numerical equivalence is untested.']
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(variants=list(result['variants']), comparisons=result['comparisons'])))


if __name__ == '__main__':
    main()
