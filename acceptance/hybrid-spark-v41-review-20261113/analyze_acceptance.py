"""Audit committed native cycles and attribute acceptance to real verify caps."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summary(cycles, requests=(), *, nominal_width):
    count = len(cycles)
    accepted = sum(row['accepted_draft_tokens'] for row in cycles)
    slots = sum(row['verify_len'] - 1 for row in cycles)
    emitted = sum(row['committed_output_tokens'] for row in cycles)
    output = sum(row['completion_tokens'] for row in requests)
    al_output = sum(row['completion_tokens'] for row in requests if row['meta_info']['spec_verify_ct'] > 0)
    prefill_only = [row for row in requests if row['meta_info']['spec_verify_ct'] == 0]
    return dict(requests=len(requests), cycles=count, accepted_drafts=accepted,
        actual_verified_draft_slots=slots, nominal_proposed_drafts=count * nominal_width,
        nominal_acceptance_rate=ratio(accepted, count * nominal_width),
        actual_cap_acceptance_rate=ratio(accepted, slots),
        accepted_drafts_per_cycle=ratio(accepted, count),
        decode_committed_tokens=emitted, decode_committed_tokens_per_cycle=ratio(emitted, count),
        output_tokens=output if requests else None, al_output_tokens=al_output if requests else None,
        prefill_only_requests=len(prefill_only),
        prefill_only_output_tokens=sum(row['completion_tokens'] for row in prefill_only),
        nsp_al=ratio(al_output, count) if requests else None,
        wide_cap_cycles=sum(row['verify_len'] > 6 for row in cycles),
        wide_cap_fraction=ratio(sum(row['verify_len'] > 6 for row in cycles), count),
        wide_graph_cycles=sum(row['graph_num_tokens'] > 6 for row in cycles),
        wide_graph_fraction=ratio(sum(row['graph_num_tokens'] > 6 for row in cycles), count),
        wide_graph_with_short_cap=sum(row['graph_num_tokens'] > 6 and row['verify_len'] <= 6
            for row in cycles),
        wide_graph_accepted_at_most_five=sum(row['graph_num_tokens'] > 6 and
            row['accepted_draft_tokens'] <= 5 for row in cycles),
        accepted_drafts_beyond_five=sum(max(row['accepted_draft_tokens'] - 5, 0) for row in cycles),
        wide_cap_accepted_at_most_five=sum(row['verify_len'] > 6 and
            row['accepted_draft_tokens'] <= 5 for row in cycles),
        accepted_histogram=dict(sorted(Counter(row['accepted_draft_tokens'] for row in cycles).items())),
        cap_histogram=dict(sorted(Counter(row['verify_len'] for row in cycles).items())),
        graph_histogram=dict(sorted(Counter(row['graph_num_tokens'] for row in cycles).items())),
        candidate_length_histogram=dict(sorted(Counter(row['candidate_length'] for row in cycles).items())),
        final_cycles_truncated_by_stop_or_budget=sum(row['committed_output_tokens'] <
            row['accepted_draft_tokens'] + 1 for row in cycles),
        accepted_run_tokens_not_emitted=sum(row['accepted_draft_tokens'] + 1 -
            row['committed_output_tokens'] for row in cycles))


def selected_survival(cycles):
    """Reliability on verified selected slots; this is a selected population."""
    result = {}
    for position in (1, 5, 10, 15):
        rows = [row for row in cycles if row['verify_len'] > position and row['survival'] is not None]
        pairs = [(row['survival'][position - 1], int(row['accepted_draft_tokens'] >= position))
                 for row in rows]
        result[str(position)] = dict(count=len(pairs),
            predicted_survival=ratio(sum(p for p, _ in pairs), len(pairs)),
            observed_survival=ratio(sum(y for _, y in pairs), len(pairs)),
            brier=ratio(sum((p - y) ** 2 for p, y in pairs), len(pairs)))
    return result


def report(results):
    def number(value, digits=3):
        return '—' if value is None else f'{value:.{digits}f}'

    def percent(value):
        return '—' if value is None else f'{100 * value:.2f}%'

    lines = ['# 原生 V4.1 接受率实测', '',
        '同一 8×H200 allocation，TP8/EP8、并发 1；DSPARK → Hybrid 顺序运行。',
        '121 个冻结 DeNovoSWE 前缀来自 16 个 instance（校准时合并同 commit fork 后为 15 个来源），实际长度 3,659–65,825 token。',
        'T=0、top_p=1、seed 起点 42（逐请求 42+index），真实 EOS，最多 512 输出 token。',
        'Hybrid runtime 与 r2 相同，使用旧校准器；新拟合参数单独交付，未混入本次对照。',
        '开启 core,reqs 决策遥测，耗时只作诊断，不用于性能加速结论；未执行数值差分。', '',
        '| 指标 | DSPARK | Hybrid |', '| --- | ---: | ---: |']
    for label, key, formatter in [
        ('请求数', 'requests', str), ('verify 轮数', 'cycles', str),
        ('accepted drafts', 'accepted_drafts', str),
        ('实际验证草稿槽位 Σ(cap−1)', 'actual_verified_draft_slots', str),
        ('实际 cap 接受率', 'actual_cap_acceptance_rate', percent),
        ('原生 nominal 接受率', 'nominal_acceptance_rate', percent),
        ('每轮 accepted drafts', 'accepted_drafts_per_cycle', number),
        ('nsp AL', 'nsp_al', number),
        ('verify 提交输出 / 轮', 'decode_committed_tokens_per_cycle', number),
        ('宽图轮次比例', 'wide_graph_fraction', percent),
        ('宽图但 cap≤6 的轮数', 'wide_graph_with_short_cap', str),
        ('接受超过五个草稿的增量', 'accepted_drafts_beyond_five', str)]:
        lines.append(f'| {label} | {formatter(results["dspark"][key])} | {formatter(results["hybrid"][key])} |')
    lines += ['',
        'Hybrid AL 相对提高 ' + percent(results['hybrid']['nsp_al'] / results['dspark']['nsp_al'] - 1)
        + '。真实 EOS 导致两边输出总量不同；不同运行轨迹不能直接当成同一步反事实对照。',
        'Hybrid 宽图中 ' + percent(ratio(results['hybrid']['wide_graph_with_short_cap'],
        results['hybrid']['wide_graph_cycles'])) + ' 的轮实际 cap≤6，表明保守的提前 flag 仍会为短链支付宽图成本。',
        '静态 DSPARK 的 native dump 没有提供 survival，其可靠性统计标为缺失；没有以零或推测概率代填。',
        '实际 cap 接受率使用 native accepted drafts / Σ(cap−1)。原生 proposed 分母按 DSPARK 每轮 5、Hybrid 每轮 15 计，Hybrid 窄轮的空槽也计入，因此保留 nominal 值但不直接横比。',
        'accepted drafts 是 native 验证接受计数；最后一轮可能在 EOS/输出预算处被截断，未全部发给客户端。另列实际提交输出，不能用 1+accepted/cycles 替代 nsp AL。',
        'nsp AL 包含有 verify 请求的首个 prefill 输出 token；严格 decode AL 只计 verify 提交输出。prefill-only 请求单独排除。', '',
        '| 真实逐轮 ctx bin | DSPARK 轮数 | DSPARK cap 接受率 | DSPARK decode AL | Hybrid 轮数 | Hybrid cap 接受率 | Hybrid decode AL | Hybrid 宽图比例 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    bins = sorted(set(results['dspark']['by_ctx_bin']) | set(results['hybrid']['by_ctx_bin']),
                  key=lambda value: int(value.split('-')[0]))
    for bin_name in bins:
        left = results['dspark']['by_ctx_bin'].get(bin_name, {})
        right = results['hybrid']['by_ctx_bin'].get(bin_name, {})
        lines.append('| ' + ' | '.join([bin_name, str(left.get('cycles', 0)),
            percent(left.get('actual_cap_acceptance_rate')), number(left.get('decode_committed_tokens_per_cycle')),
            str(right.get('cycles', 0)), percent(right.get('actual_cap_acceptance_rate')),
            number(right.get('decode_committed_tokens_per_cycle')), percent(right.get('wide_graph_fraction'))]) + ' |')
    lines += ['',
        '8K=8192 token。按 native commit cycle 的真实 ctx_len 分组；末档仅覆盖最长冻结前缀及其输出，不代表完整测到 72K。', '',
        '| Hybrid 候选来源 | 轮数 | 实际草稿槽位 | cap 接受率 | accepted drafts / 轮 | decode AL |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for source, group in results['hybrid']['by_source'].items():
        lines.append(f'| {source} | {group["cycles"]} | {group["actual_verified_draft_slots"]} | '
            f'{percent(group["actual_cap_acceptance_rate"])} | {number(group["accepted_drafts_per_cycle"])} | '
            f'{number(group["decode_committed_tokens_per_cycle"])} |')
    lines += ['', '候选来源是该轮选择结果；不同来源的请求位置与 cap 分布不同，上表不能解释为来源之间的因果效果。', '',
        '逐请求 rid、native 前缀、accepted 计数、cap/accepted 直方图全部对账；额外 overlap forward 不计入接受率。',
        f'DSPARK 排除 {results["dspark"]["excluded_decision_count"]} 条未提交观测，Hybrid 排除 '
        f'{results["hybrid"]["excluded_decision_count"]} 条。完整逐轮数据在 `cycles.csv`，输入逐文件指纹及各源任务计数在 `analysis.json`。', '',
        f'真实采样 smoke：T=0.7 输出 {results["sampling-smoke"]["output_tokens"]} token，'
        f'随后 greedy recovery 输出 {results["greedy-recovery"]["output_tokens"]} token；'
        '采样轮全部回退 MTP 并记录 non_greedy_batch。', '',
        '本实验测量接受率与集成状态，没有比较输出 token 内容，也不证明 SWE 解题成功率或数值无损。', '']
    if 'managed_run' in results:
        run = results['managed_run']
        lines += [f'managed UUID：`{run["uuid"]}`；GPU：`{run["job_id"]}`；'
            f'terminal phase：{run["terminal_phase"]}；reconciliation：`{run["terminal_reconciled_at"]}`。', '']
    return '\n'.join(lines)


def align(folder, phase, *, variant, dump_name='decision-records.json'):
    result = read(folder / phase / 'result.json')
    native = read(folder / phase / 'native-cycles.json')
    requests = result['requests']
    assert len({r['request_id'] for r in requests}) == len(requests) == len(native)
    assert {r['sampling']['seed'] for r in requests} == set(range(42, 42 + len(requests)))
    natives = {row['request_id']: row for row in native}
    dump = read(folder / dump_name)
    decisions = defaultdict(list)
    for step in dump['records']:
        for detail in step.get('reqs') or []:
            decisions[detail['rid']].append((step, detail))
    nominal = 15 if variant == 'hybrid' else 5
    offsets, joined, exclusions = Counter(), [], []
    for request in requests:
        rid = request['request_id']
        record = natives[rid]
        cycles = record['cycles']
        meta = request['meta_info']
        assert request['sampling']['temperature'] == (0.7 if phase == 'sampling-smoke' else 0)
        assert meta['spec_verify_ct'] == len(cycles)
        assert sum(c['accepted_draft_tokens'] for c in cycles) == meta['spec_num_correct_drafts']
        if cycles:
            assert meta['spec_num_proposed_drafts'] == nominal * len(cycles)
        candidates = decisions.get(rid, [])
        # Infer the prefix convention from every committed cycle rather than
        # assuming the observation includes the current bonus/anchor token.
        valid_offsets = []
        for offset in (0, 1):
            if all(any(detail['prefix_len'] + offset == cycle['ctx_len'] and
                       detail['correct_drafts'] == cycle['accepted_draft_tokens']
                       for _, detail in candidates) for cycle in cycles):
                valid_offsets.append(offset)
        if cycles:
            assert len(valid_offsets) == 1, (rid, 'ambiguous or missing prefix alignment', valid_offsets)
            offset = valid_offsets[0]
            offsets[str(offset)] += len(cycles)
        used, caps = set(), Counter()
        for cycle in cycles:
            matches = [index for index, (_, detail) in enumerate(candidates)
                       if index not in used and detail['prefix_len'] + offset == cycle['ctx_len']
                       and detail['correct_drafts'] == cycle['accepted_draft_tokens']]
            assert len(matches) == 1, (rid, cycle['cycle_id'], matches)
            index = matches[0]
            used.add(index)
            step, detail = candidates[index]
            cap = detail['verify_len']
            accepted = cycle['accepted_draft_tokens']
            assert 1 <= cap <= nominal + 1 and 0 <= accepted <= cap - 1
            assert detail['acc_len'] == accepted + 1
            assert 0 <= cycle['committed_output_tokens'] <= detail['acc_len']
            assert step['bs'] == 1 and step['verify_tokens_graph_key'] >= cap
            survival = detail.get('survival')
            if survival is not None:
                assert len(survival) == nominal
                assert all(math.isfinite(p) and 0 <= p <= 1 for p in survival)
                assert all(a + 0.00011 >= b for a, b in zip(survival, survival[1:]))
            if variant == 'hybrid':
                assert survival is not None, 'Hybrid must export selected survival probabilities'
                source, length = detail['candidate_source'], detail['candidate_length']
                assert source in {'mtp', 'ngram', 'extension'} and cap - 1 <= length <= nominal
            else:
                source, length = 'mtp', nominal
                assert cap == 6, 'DSPARK baseline must attest static six-row verification'
            caps[cap] += 1
            lower = cycle['ctx_len'] // 8192 * 8192
            joined.append(dict(variant=variant, phase=phase, request_id=rid,
                sample_id=request['sample_id'], instance_id=request.get('provenance', {}).get('instance_id'),
                **cycle, verify_len=cap, graph_num_tokens=step['verify_tokens_graph_key'],
                candidate_source=source, candidate_length=length,
                survival=survival, fallback_reason=step.get('hybrid_fallback_reason'),
                forward_ct=step['forward_ct'], prefix_len=detail['prefix_len'],
                ctx_bin=f'{lower // 1024}-{(lower + 8192) // 1024}K'))
        if 'spec_cap_lens_histogram' in meta:
            observed = {index: value for index, value in enumerate(meta['spec_cap_lens_histogram']) if value}
            assert observed == dict(caps), (rid, 'cap histogram differs', observed, caps)
        if 'spec_correct_drafts_histogram' in meta:
            observed = {index: value for index, value in enumerate(meta['spec_correct_drafts_histogram']) if value}
            assert observed == dict(Counter(c['accepted_draft_tokens'] for c in cycles))
        assert record['prefill_tokens'] + sum(c['committed_output_tokens'] for c in cycles) == request['completion_tokens']
        assert all(candidates[index][1]['prefix_len'] >= candidates[last][1]['prefix_len']
                   for last, index in zip(sorted(used), sorted(used)[1:])), rid
        for index, (step, detail) in enumerate(candidates):
            if index not in used:
                exclusions.append(dict(request_id=rid, forward_ct=step['forward_ct'],
                    prefix_len=detail['prefix_len'], reason='uncommitted overlap observation'))
    output = summary(joined, requests, nominal_width=nominal)
    output.update(prefix_alignment_ctx_minus_dump_prefix=dict(offsets),
        excluded_decisions=exclusions, excluded_decision_count=len(exclusions),
        unmeasured_requests_in_dump=len(set(decisions) - {r['request_id'] for r in requests}),
        by_source={}, by_ctx_bin={}, by_instance={}, selected_verified_survival=selected_survival(joined))
    for key, field in [('by_source', 'candidate_source'), ('by_ctx_bin', 'ctx_bin'), ('by_instance', 'instance_id')]:
        for value in sorted({row[field] for row in joined}, key=str):
            group = [row for row in joined if row[field] == value]
            output[key][value] = summary(group, nominal_width=nominal)
            output[key][value]['unique_requests'] = len({row['request_id'] for row in group})
            output[key][value]['selected_verified_survival'] = selected_survival(group)
    return output, joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, cycles = {}, []
    for variant in ('dspark', 'hybrid'):
        results[variant], rows = align(args.root / variant, 'measured', variant=variant)
        assert results[variant]['requests'] == 121
        cycles.extend(rows)
    measured = {variant: {row['sample_id']: row for row in
        read(args.root / variant / 'measured/result.json')['requests']}
        for variant in ('dspark', 'hybrid')}
    assert set(measured['dspark']) == set(measured['hybrid'])
    for sample_id, row in measured['dspark'].items():
        other = measured['hybrid'][sample_id]
        assert row['input_ids'] == other['input_ids']
        assert row['provenance'] == other['provenance'] and row['sampling'] == other['sampling']
    results['input_coverage'] = dict(prefixes=len(measured['dspark']),
        source_instances=len({r['provenance']['instance_id'] for r in measured['dspark'].values()}),
        min_prompt_tokens=min(len(r['input_ids']) for r in measured['dspark'].values()),
        max_prompt_tokens=max(len(r['input_ids']) for r in measured['dspark'].values()),
        exact_frozen_inputs_equal_across_variants=True)
    for phase in ('sampling-smoke', 'greedy-recovery'):
        result, smoke_cycles = align(args.root / 'hybrid', phase, variant='hybrid',
                          dump_name='decision-records-after-smoke.json')
        assert result['requests'] == 1 and result['output_tokens'] > 0
        if phase == 'sampling-smoke':
            assert set(result['by_source']) == {'mtp'}
            assert all(row['fallback_reason'] == 'non_greedy_batch' for row in smoke_cycles)
        else:
            assert all(row['fallback_reason'] is None for row in smoke_cycles)
        results[phase] = result
    inventory = {}
    for pattern in ('*/measured/result.json', '*/measured/native-cycles.json', '*/decision-records*.json',
                    'hybrid/sampling-smoke/*.json', 'hybrid/greedy-recovery/*.json', 'experiment.json'):
        for path in args.root.glob(pattern):
            raw = path.read_bytes()
            inventory[str(path.relative_to(args.root))] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    results.update(schema_version=1, bin_width=8192, input_inventory=inventory,
        timing_scope='diagnostic only: decision telemetry enabled', numerical_equivalence_tested=False,
        definitions=dict(actual_cap_acceptance_rate='accepted drafts / sum(verify cap - 1)',
            nominal_acceptance_rate='accepted drafts / native proposed drafts (5 or 15 per cycle)',
            nsp_al='output tokens from requests with verifies, including their initial prefill token, / verify cycles; prefill-only requests excluded',
            decode_committed_tokens_per_cycle='output tokens committed by verify / verify cycles',
            bins='native committed-cycle ctx_len; no prompt-bin substitution',
            selected_verified_survival='selected candidates and positions actually verified; rounded native probabilities'))
    receipts_dir = args.root.parents[1]
    manifest = receipts_dir / 'run/run.json'
    if manifest.exists():
        run = read(manifest)
        platform = run['yicloud']
        results['managed_run'] = dict(uuid=run['uuid'], job_id=platform['job_id'],
            terminal_phase=platform.get('terminal_phase'),
            terminal_reconciled_at=platform.get('terminal_reconciled_at'))
    (args.output_dir / 'analysis.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    (args.output_dir / 'RESULTS.md').write_text(report(results))
    with (args.output_dir / 'cycles.csv').open('w') as stream:
        fields = [key for key in cycles[0] if key != 'survival']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in cycles)
    print(json.dumps({variant: {key: results[variant][key] for key in ('requests', 'cycles',
        'accepted_drafts', 'actual_cap_acceptance_rate', 'nominal_acceptance_rate', 'nsp_al')}
        for variant in ('dspark', 'hybrid')}, indent=2))


if __name__ == '__main__':
    main()
