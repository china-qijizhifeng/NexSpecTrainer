# Compact verify I/O fusion

This experiment separates exact data movement from acceptance and model
arithmetic. The new `fused_verify_io` flag defaults to false and requires
`compact_verify=true`. The r5 comparison used `fused_verify=false`; the later
review optimization also supports scatter into the native graph epilogue.

Implemented changes:

- One Triton launch packs positions, cache locations, token IDs and original
  window indices from the existing CSR request boundaries. Buffers are reused.
- One launch scatters logits and hidden states, reading CSR starts directly
  instead of rebuilding starts independently for each tensor. Full-width
  layouts reuse their packed input views.
- The proposal graph's existing CSR buffers are reused when native planning
  has not clipped its lengths.

The six/sixteen graph choice still reads the cap vector on the host. A normal
kernel cannot remove that dependency. This change does not fuse or alter
acceptance, logits adjustments, hidden projection, or KV/history commits.

Validation records:

- [CPU differential contract](cpu-contract.json): 22 scenarios, heterogeneous
  lengths, empty/padded requests, non-contiguous input storage and exact
  NaN/negative-zero copying.
- [Native patch validation](patch-validation.json): pristine validation,
  application and idempotency; 16 pinned native source files.
- Runtime configuration/history/allocation tests: 13 passed.
- [r1](r1/preparation.json): rejected by the GPU differential gate before model
  initialization. The fixture used a six-column anchor matrix, while the
  pinned CUDA gather indexes anchors with the fifteen-column draft stride.
  CPU indexing does not share that assumption. The fixture was corrected to
  the native CUDA contract; no kernel change was made for the retry.
- [r2](r2/preparation.json): all 22 eager GPU differential scenarios passed;
  the mixed FP32/BF16 graph replay warmup then rejected a shared local variable
  with incompatible branch types. The fix uses distinct branch-local values.
  No model was loaded.
- [r3](r3/preparation.json): [22 GPU bitwise scenarios plus five changing-input graph replays](r3/artifacts/run/full-model/gpu-io-contract.json)
  passed. The benchmark driver then rejected its top-level vocabulary lookup;
  V4.1 stores these dimensions in `text_config`. No model was loaded.
- [r4](r4/preparation.json): GPU differential checks passed again. The benchmark
  harness extracted an unrelated out-of-tree platform hook and triggered
  conflicting model-stack imports. Extraction now selects only the two real
  CUDA cache gather methods and uses a platform facade. No model was loaded.
- [r5](r5/preparation.json): frozen source `a3b3cfb5ed32156f29c1e459a48c8b8b130c5788`.
  GPU bitwise/graph checks and microbenchmarks precede full-model serving tests.

The complete-model comparison uses one 8×H200 allocation, TP8/EP8, concurrency
one, T=0/seed 42, and nine frozen DeNovoSWE prefixes selected by ID from each 8K
context bin through 64K. It retains real EOS and max 256 output tokens. Each
variant runs forward/reverse unprofiled requests, 16 event-timed cycles per bin,
and a bounded 64K CPU/CUDA trace. All actual requests run through `nsp eval`.

The [r5 analysis](r5/analysis.json) is complete. At 64K, compact → fused I/O
rank-0 medians were 13.0645 → 12.7078 ms/cycle (−2.73%), 10.6450 → 10.6083 ms
target forward and 11.6595 → 11.3870 ms total verify. Prepare remained costly
at 0.5507 → 0.6566 ms. Unprofiled throughput was 70.864/71.676 →
70.821/72.503 tokens/s across the two request orders; this does not establish
a stable throughput gain. The historical output-equality gate failed (4/9
equal in the first order), while all nsp evaluations completed.

The six-row isolated benchmark reduced eager pack from 0.16575 to 0.01557 ms
and scatter from 0.06836 to 0.01515 ms; captured pack/scatter were
0.00285/0.00450 ms. These isolated timings do not substitute for full-cycle
measurements. GPU, controller and observer are terminal, managed reconciliation
recorded resource release, and 1,055 transferred file hashes were verified.
The follow-up [review performance run](../hybrid-spark-v41-review-20261113/README.md)
targets earlier tier selection and graph-contained acceptance.

Reproduce local contract checks:

```bash
PYTHONPATH=. python3 acceptance/hybrid-spark-v41-fusion-20261113/io_contract.py \
  --sglang-root /path/to/pinned/sglang --device cpu --output cpu-contract.json
```
