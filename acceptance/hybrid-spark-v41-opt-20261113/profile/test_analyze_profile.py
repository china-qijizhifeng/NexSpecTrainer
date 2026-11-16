"""Protect attribution against double-counting overlapping GPU streams."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from analyze_profile import event_summary, trace_summary, union


class AttributionTests(unittest.TestCase):
    def test_overlapping_streams_count_union(self):
        self.assertEqual(union([(0, 4), (2, 6), (9, 10), (3, 5)]), 7)

    def test_trace_links_gpu_to_launch_inside_nested_stage(self):
        events = []
        for i in range(8):
            t = i * 10000
            events += [dict(ph='X', name='HS/cycle', cat='user_annotation', pid=1, tid=1, ts=t, dur=6000),
                       dict(ph='X', name='HS/target_forward', cat='user_annotation', pid=1, tid=1,
                            ts=t+100, dur=1000),
                       # Profiler exports both CPU and GPU annotations. Only
                       # CPU annotations own launches; GPU spans measure wall.
                       dict(ph='X', name='HS/cycle', cat='gpu_user_annotation', pid=0, tid=0,
                            ts=t+2500, dur=6000),
                       dict(ph='X', name='HS/target_forward', cat='gpu_user_annotation', pid=0, tid=0,
                            ts=t+2900, dur=1700)]
            for j in range(2):
                cid = i * 10 + j
                events += [dict(ph='X', name='cudaGraphLaunch', cat='cuda_runtime', pid=1, tid=1,
                                ts=t+200+j*20, dur=10, args={'correlation': cid}),
                           dict(ph='X', name='gemm' if j == 0 else 'ncclAllReduce', cat='kernel',
                                pid=0, tid=j, ts=t+3000+j*500, dur=1000, args={'correlation': cid})]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.json.gz'
            with gzip.open(path, 'wt') as output:
                json.dump(dict(traceEvents=events), output)
            result = trace_summary(path)
        self.assertEqual(result['retained_cycles'], 5)
        self.assertEqual(result['retained_kernels'], 10)
        self.assertEqual(result['kernel_active_ms'], 7.5)
        self.assertEqual(result['stages']['target_forward']['union_ms'], 7.5)
        self.assertEqual(result['categories']['matrix']['summed_ms'], 5)
        self.assertEqual(result['categories']['communication']['summed_ms'], 5)
        self.assertEqual(result['stage_kernel_active_per_cycle']['target_forward']['median_ms'], 1.5)
        self.assertEqual(result['cycles'], 8)
        self.assertEqual(result['gpu_cycle_wall']['median_ms'], 6)
        self.assertEqual(result['gpu_cycle_busy']['median_ms'], 1.5)
        self.assertEqual(result['gpu_cycle_no_kernel']['median_ms'], 4.5)

    def test_nested_event_spans_do_not_double_count(self):
        spans = [dict(name=name, start_ms=start, elapsed_ms=elapsed, cpu_ms=elapsed)
                 for name, start, elapsed in [('cycle',0,10), ('draft',0,2), ('draft_forward',.1,1.5),
                                               ('verify',3,6), ('target_forward',3.5,5)]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'events.json'
            path.write_text(json.dumps(dict(rank=0, mode='events', cycles=[dict(prompt_tokens=65536, spans=spans)])))
            result = event_summary(path)
        self.assertEqual(result['stages']['outside_stage_spans']['median_ms'], 2)

    def test_gpu_annotation_streams_share_one_logical_cycle(self):
        events = []
        for i in range(8):
            t = i * 10000
            events.append(dict(ph='X', name='HS/cycle', cat='user_annotation', pid=1, tid=1,
                               ts=t, dur=2000, args={'External id': i + 1}))
            # A D2H can put the same user annotation on a second CUDA stream.
            # Both intervals belong to the same cycle and overlap.
            for stream, start, duration in ((0, 2500, 6000), (1, 7000, 2)):
                events.append(dict(ph='X', name='HS/cycle', cat='gpu_user_annotation',
                                   pid=0, tid=stream, ts=t+start, dur=duration,
                                   args={'External id': i + 1}))
            events.append(dict(ph='X', name='gemm', cat='kernel', pid=0, tid=0,
                               ts=t+3000, dur=1500))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.json.gz'
            with gzip.open(path, 'wt') as output:
                json.dump(dict(traceEvents=events), output)
            result = trace_summary(path)
        self.assertEqual(result['gpu_cycle_wall']['n'], 5)
        self.assertEqual(result['gpu_cycle_wall']['median_ms'], 6)
        self.assertEqual(result['gpu_cycle_busy']['median_ms'], 1.5)
        self.assertEqual(result['gpu_cycle_no_kernel']['median_ms'], 4.5)


if __name__ == '__main__':
    unittest.main()
