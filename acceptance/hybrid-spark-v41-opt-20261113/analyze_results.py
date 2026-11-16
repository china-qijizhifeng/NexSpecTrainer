"""Read native optimization receipts and compare pooled, identical populations."""
import argparse
from collections import Counter
import hashlib
import json
from math import fsum
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hybrid-spark-v41-20261112'))
from analyze_denovo_overhead import decode_groups


def read(path):
    return json.loads(path.read_text())


def aggregate(rows):
    output=sum(row['completion_tokens'] for row in rows)
    verifies=sum(row['meta_info']['spec_verify_ct'] for row in rows)
    al_tokens=sum(row['completion_tokens'] for row in rows if row['meta_info']['spec_verify_ct'] > 0)
    http=fsum(row['duration_seconds'] for row in rows)
    server=fsum(row['meta_info']['e2e_latency'] for row in rows)
    caps=Counter()
    for row in rows:
        caps.update({str(i):count for i,count in enumerate(row['meta_info'].get('spec_cap_lens_histogram', [])) if count})
    return dict(requests=len(rows),output_tokens=output,verify_cycles=verifies,
        al=al_tokens/verifies if verifies else None,al_tokens=al_tokens,http_seconds=http,server_seconds=server,
        output_tokens_per_http_second=output/http if http else None,
        cap_histogram=dict(caps))


def analyze(root):
    summary=read(root/'summary.json')
    assert summary['all_variants_same_allocation']
    expected=read(root/'inputs.json')['samples']
    ids=[row['id'] for row in expected]
    outputs={}
    variants={}
    fingerprints={}
    requested=summary.get('variants', ['before','static','compact'])
    measured=[variant for variant in requested if variant in summary['results']]
    if 'before' not in measured:
        raise ValueError('original implementation did not finish; no comparison is available')
    for variant in measured:
        folder=root/variant
        status=read(folder/'measured-show.stdout')
        assert status['state']=='succeeded'
        path=Path(status['path'])/'attempts/0001/requests.jsonl'
        # Receipts may have moved from their original shared filesystem.
        path=folder/'nsp/runs'/status['id']/'attempts/0001/requests.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert [row['sample_id'] for row in rows]==ids
        assert [len(row['input_ids']) for row in rows]==[sample['tokens'] for sample in expected]
        for first,row in zip(outputs.get('before',rows),rows,strict=True):
            assert first['input_ids']==row['input_ids']
        outputs[variant]=rows
        variants[variant]=aggregate(rows)
        variants[variant]['performance']=summary['results'][variant]['result']['performance']
        groups=decode_groups(folder/'server.log')
        assert len(groups)==len(rows)+2, (variant,len(groups))
        steady=[step['interval_ms'] for group in groups[2:] for step in group['decode'][1:-1]]
        variants[variant]['scheduler_steady_interval_ms']=dict(count=len(steady),
            median=statistics.median(steady),mean=statistics.mean(steady))
        variants[variant]['target_graph_flags']=Counter(step['cuda_graph'] for group in groups[2:] for step in group['decode'])
        for path in (folder/'launch.json',folder/'server-info.json',folder/'server.log',path):
            fingerprints[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    comparisons={}
    for variant in measured[1:]:
        before=outputs['before'];after=outputs[variant]
        identical=[first['output_ids']==second['output_ids'] for first,second in zip(before,after,strict=True)]
        equal_indices=[i for i,same in enumerate(identical) if same]
        comparisons[variant]=dict(exact_output_matches=sum(identical),requests=len(ids),
            mismatches=[ids[i] for i,same in enumerate(identical) if not same],
            before_on_equal_outputs=aggregate([before[i] for i in equal_indices]),
            after_on_equal_outputs=aggregate([after[i] for i in equal_indices]))
    bins=[]
    for lower in range(0,65537,8192):
        positions=[i for i,row in enumerate(expected) if row['provenance']['ctx_bin']['lower']==lower]
        bins.append(dict(lower=lower,upper=lower+8192,
            variants={variant:aggregate([rows[i] for i in positions]) for variant,rows in outputs.items()},
            exact_output_matches={variant:sum(outputs['before'][i]['output_ids']==outputs[variant][i]['output_ids']
                for i in positions) for variant in measured[1:]}))
    return dict(variants=variants,comparisons=comparisons,bins=bins,source_sha256=fingerprints,
        acceptance_passed=summary['passed'],error=summary.get('error'),
        incomplete_variants=[variant for variant in requested if variant not in measured],
        performance_scope='serial HTTP durations include prefill; internal scheduler intervals include CPU/GPU/collectives, not pure GPU latency',
        quality_scope='18 prefix continuations, no SWE success measurement or target-only equivalence claim')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.root)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('variants','comparisons')},indent=2))


if __name__=='__main__':
    main()
