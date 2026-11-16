"""Recorded-probe contract tests; no synthetic model correctness claim."""
from copy import deepcopy
import unittest

from analyze_causal import compare, trace_group


def logits(predictions):
    return dict(shape=[len(predictions), 100], torch_argmax=predictions,
        top_ids=[[p, (p + 1) % 100] for p in predictions],
        top_logits=[[1.0, 0.99] for p in predictions])


def hybrid_group():
    return dict(prompt_tokens=6705, prefill=dict(kind='target_forward',
        seq_lens=[6705], logits=logits([10])), steps=[dict(kind='accept',
        prefix_lens=[6705], candidates=[[10, 11, 12]], correct_len=[1],
        bonus=[20], commit_lens=[2], verify_lens=[3],
        out_tokens=[[11, 20, 12]], logits=logits([11, 20, 30]))])


class CausalAnalysisTests(unittest.TestCase):
    def test_reconstructs_accept_and_ignores_next_partial_prefill(self):
        group = hybrid_group()
        group['steps'].append(dict(kind='target_forward', seq_lens=[4096], logits=logits([99])))
        trace = trace_group(group, 'hybrid')
        self.assertEqual(trace['tokens'], [10, 11, 20])
        self.assertEqual(trace['checks']['assembly_disagreements'], 0)
        self.assertEqual(trace['checks']['committed_argmax_disagreements'], 0)
        self.assertEqual(trace['positions'][2][1], 1)

    def test_detects_corrupted_output_even_with_correct_accept_len(self):
        group = hybrid_group()
        group['steps'][0]['out_tokens'][0][1] = 21
        trace = trace_group(group, 'hybrid')
        self.assertEqual(trace['checks']['assembly_disagreements'], 1)
        self.assertEqual(trace['checks']['committed_argmax_disagreements'], 1)

    def test_first_difference_has_identical_history_across_shapes(self):
        hybrid = trace_group(hybrid_group(), 'hybrid')
        target_group = dict(prompt_tokens=6705, prefill=dict(kind='target_forward',
            seq_lens=[6705], logits=logits([10])), steps=[
                dict(kind='target_forward', seq_lens=[6706], input_tail=[10], logits=logits([11])),
                dict(kind='target_forward', seq_lens=[6707], input_tail=[11], logits=logits([22])),
                dict(kind='target_forward', seq_lens=[4096], input_tail=[99], logits=logits([99])),
                dict(kind='target_forward', seq_lens=[8192], input_tail=[99] * 8, logits=logits([99]))])
        target = trace_group(target_group, 'target')
        result = compare(target, hybrid)
        self.assertEqual(result['first_difference'], 2)
        self.assertEqual(result['identical_output_prefix_tokens'], 2)
        self.assertEqual(result['first']['argmax'], 22)
        self.assertEqual(result['second']['argmax'], 20)
        self.assertEqual(result['second']['output_role'], 'bonus')
        changed = deepcopy(hybrid)
        changed['tokens'].append(99)
        self.assertEqual(compare(target, changed)['first_difference'], 2)


if __name__ == '__main__':
    unittest.main()
