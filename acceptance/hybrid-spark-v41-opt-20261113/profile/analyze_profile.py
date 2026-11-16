"""Separate stream elapsed timing from trace kernel-active timing."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import statistics


def union(intervals):
    total, end = 0.0, float('-inf')
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        total += max(0.0, stop - max(end, start))
        end = max(end, stop)
    return total


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(n=0, median_ms=None, mean_ms=None, p10_ms=None, p90_ms=None)
    return dict(n=len(values), median_ms=statistics.median(values), mean_ms=statistics.mean(values),
                p10_ms=values[int((len(values)-1)*.1)], p90_ms=values[int((len(values)-1)*.9)])


def event_summary(path):
    record = json.loads(path.read_text())
    stages, cpu = defaultdict(list), defaultdict(list)
    cycles = record['cycles']
    for row in cycles:
        siblings = []
        for span in row['spans']:
            stages[span['name']].append(span['elapsed_ms'])
            cpu[span['name']].append(span['cpu_ms'])
            if span['name'] not in {'cycle', 'target_forward', 'verify_prepare', 'draft_forward'}:
                siblings.append((span['start_ms'], span['start_ms'] + span['elapsed_ms']))
        cycle = next(s for s in row['spans'] if s['name'] == 'cycle')
        stages['outside_stage_spans'].append(max(0, cycle['elapsed_ms'] - union(siblings)))
    return dict(rank=record['rank'], mode=record['mode'],
                prompt_tokens=sorted({r['prompt_tokens'] for r in cycles}),
                stages={key: distribution(value) for key, value in stages.items()},
                cpu={key: distribution(value) for key, value in cpu.items()})


def classify(name):
    name = name.lower()
    if re.search(r'nccl|all.?reduce|all.?gather|reduce.?scatter|all_to_all|alltoall|nvshmem|nvlink', name):
        return 'communication'
    if re.search(r'memcpy|memset', name):
        return 'memory_copy'
    if re.search(r'attn|attention|flash_fwd|flashinfer.*decode|sparse_decode|paged_decode|mla_metadata', name):
        return 'attention'
    if re.search(r'mhc|hc_mix|hc_split|hc_combine', name):
        return 'mhc'
    if re.search(r'index_logits|topk_select|topk_small|rope_tail|indexer', name):
        return 'indexer'
    if re.search(r'gemmuniversal.*mixedinput|w4a16', name):
        return 'moe_w4a16_gemm'
    if re.search(r'finalizemoerouting|doactivation|expandinputrows|expertprefix|router_triton|computestrides', name):
        return 'moe_routing_activation'
    if re.search(r'gemm|gemv|matmul|cublas|nvjet|fmha', name):
        return 'matrix'
    if re.search(r'quant|norm|rope|silu', name):
        return 'quant_norm_rope'
    if re.search(r'ngram|hash|engram', name):
        return 'ngram_engram'
    return 'other'


def trace_summary(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as source:
        trace = json.load(source)
    events = [e for e in trace['traceEvents'] if e.get('ph') == 'X' and e.get('dur', 0) > 0]
    spans = [e for e in events if e.get('name', '').startswith('HS/')
             and e.get('cat') == 'user_annotation']
    cycles = sorted([s for s in spans if s['name'] == 'HS/cycle'], key=lambda s:s['ts'])
    # Profiler startup and stop perturb the capture boundaries.
    keep = cycles[2:-1] if len(cycles) >= 6 else cycles
    def owner(event):
        time = event['ts']
        containing = [s for s in spans if s.get('pid') == event.get('pid') and
                      s.get('tid') == event.get('tid') and s['ts'] <= time <= s['ts'] + s['dur']]
        return min(containing, key=lambda s:s['dur']) if containing else None
    runtimes = {}
    externals = {}
    for event in events:
        args = event.get('args', {})
        if event.get('cat') in ('cuda_runtime', 'cuda_driver'):
            if 'correlation' in args:
                runtimes[args['correlation']] = event
            if 'External id' in args:
                externals[args['External id']] = event
    kernels = [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    names, categories, stages, per_cycle = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    per_stage_cycle, per_stage_category = defaultdict(list), defaultdict(list)
    missing, linked = 0, 0
    for event in kernels:
        args = event.get('args', {})
        launch = runtimes.get(args.get('correlation')) or externals.get(args.get('External id'))
        stage = owner(launch) if launch else None
        linked += int(stage is not None)
        cycle = next((c for c in keep if launch and c['ts'] <= launch['ts'] <= c['ts'] + c['dur']), None)
        if cycle is None:
            if stage is None:
                missing += 1
            continue
        interval = (event['ts'], event['ts'] + event['dur'])
        names[event['name']].append(event['dur'] / 1000)
        categories[classify(event['name'])].append(interval)
        stages[stage['name'][3:] if stage else 'unattributed'].append(interval)
        per_cycle[cycle['ts']].append(interval)
        if stage:
            per_stage_cycle[stage['name'][3:], cycle['ts']].append(interval)
            per_stage_category[stage['name'][3:], classify(event['name'])].append(interval)
    name_rows = [dict(name=name, count=len(values), summed_ms=sum(values), mean_ms=statistics.mean(values))
                 for name, values in names.items()]
    name_rows.sort(key=lambda r:r['summed_ms'], reverse=True)
    active = [interval for group in per_cycle.values() for interval in group]
    wall = max((b for a,b in active), default=0) - min((a for a,b in active), default=0)
    gpu_annotations = [e for e in events if e.get('cat') == 'gpu_user_annotation'
                       and e.get('name') == 'HS/cycle']
    # A host synchronization can export one annotation per CUDA stream. The
    # External id identifies the logical CPU cycle, independent of stream count.
    gpu_groups = defaultdict(list)
    for index, event in enumerate(gpu_annotations):
        external = event.get('args', {}).get('External id')
        key = (event.get('pid'), external) if external is not None else ('unlinked', index)
        gpu_groups[key].append(event)
    gpu_cycles = []
    kept_external_ids = {c.get('args', {}).get('External id') for c in keep}
    for key, group in gpu_groups.items():
        if None not in kept_external_ids and key[1] not in kept_external_ids:
            continue
        start = min(e['ts'] for e in group)
        stop = max(e['ts'] + e['dur'] for e in group)
        gpu_cycles.append(dict(ts=start, dur=stop-start))
    gpu_cycles.sort(key=lambda e:e['ts'])
    if None in kept_external_ids and len(gpu_cycles) >= 6:
        gpu_cycles = gpu_cycles[2:-1]
    gpu_wall, gpu_busy, gpu_gap = [], [], []
    for cycle in gpu_cycles:
        a, b = cycle['ts'], cycle['ts'] + cycle['dur']
        busy = union([(max(a,e['ts']), min(b,e['ts']+e['dur'])) for e in kernels
                      if e['ts'] < b and e['ts']+e['dur'] > a])
        gpu_wall.append(cycle['dur']/1000)
        gpu_busy.append(busy/1000)
        gpu_gap.append(max(0, cycle['dur']-busy)/1000)
    return dict(total_kernels=len(kernels), retained_kernels=sum(r['count'] for r in name_rows),
                kernels_linked_to_stage=linked,
                stage_linkage_fraction=linked/len(kernels) if kernels else None,
                unmatched_kernels=missing, cycles=len(cycles), retained_cycles=len(keep),
                kernel_active_ms=union(active) / 1000, gpu_span_ms=wall / 1000,
                kernel_active_per_cycle=distribution([union(v)/1000 for v in per_cycle.values()]),
                gpu_cycle_annotations=len(gpu_annotations), gpu_logical_cycles=len(gpu_groups),
                gpu_cycle_wall=distribution(gpu_wall), gpu_cycle_busy=distribution(gpu_busy),
                gpu_cycle_no_kernel=distribution(gpu_gap),
                categories={k:dict(union_ms=union(v)/1000, summed_ms=sum(b-a for a,b in v)/1000)
                            for k,v in categories.items()},
                stages={k:dict(union_ms=union(v)/1000, summed_ms=sum(b-a for a,b in v)/1000)
                        for k,v in stages.items()}, top_kernels=name_rows[:60],
                stage_kernel_active_per_cycle={stage:distribution([
                    union(intervals)/1000 for (key, cycle), intervals in per_stage_cycle.items() if key == stage])
                    for stage in stages},
                stage_categories={stage:{category:dict(union_ms=union(intervals)/1000,
                    summed_ms=sum(b-a for a,b in intervals)/1000)
                    for (key, category), intervals in per_stage_category.items() if key == stage}
                    for stage in stages},
                warning='single TP rank; category unions can overlap; graph correlation coverage must be checked')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = dict(events={}, traces={})
    for path in sorted(args.root.glob('*/events-bin-*/events-rank-*.json')):
        output['events'][str(path.relative_to(args.root))] = event_summary(path)
    for path in sorted(args.root.glob('*/trace-bin-*/*.trace.json.gz')):
        output['traces'][str(path.relative_to(args.root))] = trace_summary(path)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(dict(event_files=len(output['events']), traces=len(output['traces']))))


if __name__ == '__main__':
    main()
