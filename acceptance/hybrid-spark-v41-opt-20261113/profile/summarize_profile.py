"""Build cross-rank, context-binned evidence from bounded profile artifacts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

from analyze_profile import distribution, event_summary, trace_summary

PRIOR = Path(__file__).resolve().parents[2] / 'hybrid-spark-v41-20261112'
sys.path.insert(0, str(PRIOR))
from analyze_denovo_overhead import aggregate, decode_groups


def summarize(root):
    result = dict(variants={}, traces={}, limitations=[
        'Nine fixed prefixes; model outputs can vary, so this is attribution, not a lossless speedup proof.',
        'Events include waits and CPU launch gaps on the current stream; no synchronization per stage.',
        'Trace instrumentation perturbs timing; CPU/CUDA trace on TP rank 0 only.',
        'DSPARK target graph includes folded work that Hybrid performs outside it.',
        'Category kernel sums/interval unions can overlap across streams and cannot be added as wall time.',
        'All variants run sequentially in one allocation; order/thermal drift is not randomized.'])
    for variant in ['dspark', 'before', 'graph']:
        folder = root / variant
        bins = []
        for index in range(9):
            directory = folder / f'events-bin-{index:02d}'
            paths = sorted(directory.glob('events-rank-*.json'))
            if not paths:
                continue
            ranks = [event_summary(path) for path in paths]
            records = [json.loads(path.read_text()) for path in paths]
            rank0 = next(r for r in ranks if r['rank'] == 0)
            cycle_values = []
            for record in records:
                values = [next(s['elapsed_ms'] for s in c['spans'] if s['name'] == 'cycle')
                          for c in record['cycles']]
                cycle_values.append(values)
            counts = {len(v) for v in cycle_values}
            if len(counts) != 1:
                raise ValueError('cross-rank sample counts differ')
            rank0_record = next(r for r in records if r['rank'] == 0)
            fractions = defaultdict(list)
            for c in rank0_record['cycles']:
                values = {s['name']:s['elapsed_ms'] for s in c['spans']}
                for key in ('verify', 'draft', 'hybrid_proposal', 'accept', 'hidden_commit', 'hybrid_commit'):
                    if key in values:
                        fractions[key].append(values[key] / values['cycle'])
            requests = defaultdict(list)
            for c in rank0_record['cycles']:
                requests[c['request_id']].append(c['index'])
            slowest = max(rank0_record['cycles'], key=lambda c: next(
                s['elapsed_ms'] for s in c['spans'] if s['name'] == 'cycle'))
            bins.append(dict(bin=index, prompt_tokens=rank0['prompt_tokens'], ranks=len(paths),
                rank0_stages=rank0['stages'], rank0_cpu=rank0['cpu'],
                rank0_mean_stage_fractions={k:statistics.mean(v) for k,v in fractions.items()},
                rank0_median_stage_fractions={k:statistics.median(v) for k,v in fractions.items()},
                rank0_request_samples=[dict(request_id=key, samples=len(indices),
                    first_capture_index=min(indices), last_capture_index=max(indices))
                    for key,indices in requests.items()],
                rank0_slowest_cycle=slowest,
                cross_rank_cycle_median_range_ms=[min(statistics.median(v) for v in cycle_values),
                                                   max(statistics.median(v) for v in cycle_values)],
                slowest_rank_per_ordinal_cycle=distribution([max(v[i] for v in cycle_values)
                                                            for i in range(next(iter(counts)))]),
                source_files=[str(p.relative_to(root)) for p in paths]))
        rows_path = folder / 'unobserved/result.json'
        rows = json.loads(rows_path.read_text())['requests'] if rows_path.exists() else []
        # Server warmup and the explicit nsp warmup precede these nine requests.
        scheduler = []
        if rows:
            groups = decode_groups(folder / 'server.log')
            matched = groups[2:2+len(rows)]
            for row, group in zip(rows, matched, strict=True):
                if sum(group['chunks']) != len(row['input_ids']):
                    raise ValueError('unobserved server request alignment differs')
                values = [item['interval_ms'] for item in group['decode'][1:-1]]
                scheduler.append(dict(sample_id=row['sample_id'], prompt_tokens=len(row['input_ids']),
                                      intervals=distribution(values), all_target_cuda_graph=all(
                                          item['cuda_graph'] for item in group['decode'][1:-1])))
        caps = defaultdict(int)
        for row in rows:
            for cap, count in enumerate(row['meta_info'].get('spec_cap_lens_histogram', [])):
                caps[cap] += count
        cap_summary = None
        if sum(caps.values()):
            cycles = sum(caps.values())
            mean_cap = sum(k*v for k,v in caps.items())/cycles
            cap_summary = dict(histogram=dict(caps), cycles=cycles, mean_cap=mean_cap,
                               cap_six_fraction=caps[6]/cycles,
                               fixed_width=6 if variant == 'dspark' else 16,
                               limit='cap row counts do not imply FLOPs or wall-time savings')
        result['variants'][variant] = dict(context_bins=bins, unobserved=aggregate(rows) if rows else None,
                                           scheduler_unobserved=scheduler, cap=cap_summary)
        for trace in sorted(folder.glob('trace-bin-*/*.trace.json.gz')):
            result['traces'][str(trace.relative_to(root))] = trace_summary(trace)
    result['input_sha256'] = {str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.glob('*/events-bin-*/events-rank-*.json'))}
    pairs = {}
    for variant in ['dspark', 'before', 'graph']:
        path = root / variant / 'unobserved/result.json'
        pairs[variant] = {r['sample_id']:r for r in json.loads(path.read_text())['requests']} if path.exists() else {}
    result['output_comparisons'] = {}
    for a,b in [('dspark','before'), ('before','graph')]:
        common = pairs[a].keys() & pairs[b].keys()
        result['output_comparisons'][a+'-vs-'+b] = dict(requests=len(common),
            identical_outputs=sum(pairs[a][key]['output_ids'] == pairs[b][key]['output_ids'] for key in common),
            equal_output_lengths=sum(len(pairs[a][key]['output_ids']) == len(pairs[b][key]['output_ids']) for key in common))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for variant, data in result['variants'].items():
        print(variant)
        for row in data['context_bins']:
            stages = row['rank0_stages']
            print(row['prompt_tokens'], {k:round(stages[k]['median_ms'], 4) if k in stages else None
                  for k in ['cycle','draft','hybrid_proposal','verify','accept','hidden_commit']})


if __name__ == '__main__':
    main()
