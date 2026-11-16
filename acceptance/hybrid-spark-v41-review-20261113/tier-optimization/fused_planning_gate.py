"""Check and time fused AV cap kernels against the preceding implementation."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from specforge.hybrid.kernels import cap_verify_layout, verify_length_one
from specforge.hybrid.selection import verify_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    cases = 0
    for horizon in (5, 15, 16, 31):
        # Strides, exact eps boundaries, ties, NaNs and infinities all matter.
        survival = torch.rand((1, horizon * 2), device="cuda")[:, ::2]
        boundary = torch.tensor([0., 1e-6, 1e-7, float("nan"), float("inf")], device="cuda")
        survival[0, :min(5, horizon)] = boundary[:min(5, horizon)]
        for length in (0, 1, 5, horizon):
            lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
            valid = ((torch.arange(horizon, device="cuda")[None] < lengths[:, None]) & (survival >= 1e-6))
            for budget in (0, 1, 5, 15, 64):
                expected = 1 + valid.sum(1, dtype=torch.int32).clamp(max=budget)
                for value in (budget, torch.tensor(budget, device="cuda", dtype=torch.int32),
                              torch.tensor(budget, device="cuda", dtype=torch.int64)):
                    actual = verify_lengths(survival, lengths, value)
                    assert torch.equal(actual, expected), (horizon, length, budget)
                    cases += 1
    for batch in (0, 1, 2, 3, 17, 129):
        for _ in range(25):
            lengths = torch.randint(0, 16, (batch,), dtype=torch.int32, device="cuda")
            planned = torch.randint(1, 17, (batch,), dtype=torch.int32, device="cuda")
            lens, starts, indptr = cap_verify_layout(lengths, planned)
            expected = torch.minimum(lengths + 1, planned)
            prefix = expected.cumsum(0).to(torch.int32)
            assert torch.equal(lens, expected)
            assert torch.equal(starts, prefix - expected)
            assert torch.equal(indptr, torch.cat((torch.zeros(1, device="cuda", dtype=torch.int32), prefix)))
            cases += 1
    survival = torch.tensor([[.99 ** (i+1) for i in range(15)]], device="cuda")
    lengths = torch.tensor([15], device="cuda", dtype=torch.int32)
    budget = torch.tensor(11, device="cuda", dtype=torch.int32)
    planned = torch.tensor([12], device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            verify_length_one(survival, lengths, budget, 1e-6)
            cap_verify_layout(lengths, planned)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_lens = verify_length_one(survival, lengths, budget, 1e-6)
        captured_csr = cap_verify_layout(lengths, planned)
    for length, cap, limit in ((5, 16, 15), (15, 9, 4), (0, 1, 0)):
        lengths.fill_(length)
        planned.fill_(cap)
        budget.fill_(limit)
        graph.replay()
        assert captured_lens.item() == 1 + min(length, limit)
        assert captured_csr[0].item() == min(length + 1, cap)
        assert captured_csr[2].tolist() == [0, min(length + 1, cap)]
        cases += 1
    lengths.fill_(15)
    planned.fill_(12)
    budget.fill_(11)

    def prior_count():
        pos = torch.arange(15, device="cuda")[None]
        return 1 + ((pos < lengths[:, None]) & (survival >= 1e-6)).sum(1, dtype=torch.int32).clamp(max=budget)

    def prior_layout():
        lens = torch.minimum(lengths + 1, planned)
        # Pinned native BuildQoIndptr is one kernel; use it when available.
        from sglang.kernels.ops.speculative.ragged_verify_kernels import BuildQoIndptr

        return lens, BuildQoIndptr.execute(verify_lens=lens)

    def measure(fn):
        for _ in range(30):
            fn()
        rows = []
        for _ in range(7):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin = time.perf_counter()
            start.record()
            for _ in range(300):
                fn()
            end.record()
            end.synchronize()
            rows.append(dict(gpu_ms_per_call=start.elapsed_time(end)/300,
                             wall_ms_per_call=(time.perf_counter()-begin)*1000/300))
        return dict(repeats=rows, gpu_ms_per_call=statistics.median(x["gpu_ms_per_call"] for x in rows),
                    wall_ms_per_call=statistics.median(x["wall_ms_per_call"] for x in rows))

    result = dict(device=torch.cuda.get_device_name(), seed=42, cases=cases,
                  scope="isolated CUDA correctness, dynamic graph replay and enqueue cadence; excludes model and TP",
                  count_prior=measure(prior_count), count_fused=measure(lambda: verify_length_one(survival, lengths, budget, 1e-6)),
                  layout_prior=measure(prior_layout), layout_fused=measure(lambda: cap_verify_layout(lengths, planned)))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("FUSED_PLANNING_GATE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
