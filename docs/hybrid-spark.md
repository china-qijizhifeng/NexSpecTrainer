# Hybrid Spark on native V4.1

This is an experimental adapter. H100/H200 kernel acceptance and the native
Hybrid model path passed. On the seventeen-request engineering suite, Hybrid
matched DSPARK on 17/17 and target-only on 16/17; the reasoning request's final
token still differs, so strict three-mode equivalence has not passed. Full
receipts and the unresolved difference are in the
[acceptance report](../acceptance/hybrid-spark-v41-20261112/README.md).

The runtime bundle is in `patches/sglang/v41-hybrid-spark-38d9e4a3fe`.
Keep the official W128 MTP frozen. The verifier has room for anchor + 15
drafts, while MTP still predicts five. GPU suffix search uses request-local
token history with deterministic longest/latest tie breaking, runner-up
agreement and backward copy length capped at 256. It cannot inspect another
request, unaccepted drafts, padding, or future output.

`specforge.hybrid.ngram.scan` dispatches to the explicit CPU reference or two
Triton kernels (tile top-two, then per-request reduction/gather). The selection
module implements conditional-to-survival conversion, contains merging, net
chain value, valid lengths, and prefix-preserving batch top-k allocation.

Serving captures scan, selection, verify IDs and layout in a
separate reusable CUDA Graph. Single-request and full-budget allocation count
valid positions directly. The native target epilogue supports the selected
chain's dynamic caps and folds committed history alongside native KV injection.
Prefill transfers appended chunks once, with complete reseeding after ownership,
array or retraction changes. `draft_graph` defaults to true; setting it false
provides the eager comparison path. `fused_verify` and `compact_verify` default
to false. Current performance experiments enable fused verification; numerical
equivalence remains unestablished and is outside those experiments.
The experimental compact adapter maps Engram hashes through the ragged request
boundaries, reads the valid row count on device during graph replay, and leaves
history commits to native acceptance. It also refreshes graph request starts
and preserves captured token tiers for non-captured batch sizes. Sparse
attention uses the same packed request mapping, with padding assigned to the
reserved zero slot; low-ratio request metadata is prepared once per forward.
Compact can
be evaluated with `fused_verify: false`; these are independent experiments.

`fused_verify_io: true` is a separate experimental data-movement optimization;
it requires `compact_verify: true` and can run with fused acceptance. One Triton kernel
packs positions, cache locations, candidate IDs and window indices directly
from the existing CSR boundaries. Another copies logits and hidden states in
one launch with reusable output buffers; full-width layouts reuse their input
views. Acceptance, logits adjustments and hidden/KV commits keep their native
contracts. The flag defaults to false. Ordinary fixed-budget compact admission
still reads the cap vector on the host. See the
[I/O fusion experiment](../acceptance/hybrid-spark-v41-fusion-20261113/README.md)
for bitwise, graph replay and full-cycle validation.

`lookahead_verify: true` scans the next exact visible prefix after the preceding
verify has committed accepted tokens and its bonus. A separate captured scan
uses the scheduler's context upper bound, and the next proposal reuses its
n-gram cache. This experimental batch-one path requires `fused_verify` and
`compact_verify`; it now supports native AV and fixed budgets.

The TP source polls the asynchronous pinned length copy without waiting, then
publishes its decision in the existing scheduler request-size header. This
adds no collective, including when the request list is empty. Every rank uses
that one decision. A ready n-gram length at most five safely admits the six-row
graph; an unknown, stale or unfinished copy preserves AV's original tier.
The same header carries one completed source confidence snapshot, preserving
FP32 bits and relay generation. Native AV still computes budget and price;
peers never make host tier decisions from rank-local copy readiness or row
contents. Missing snapshots use native's no-history path. This prevents the
sixteen-versus-six-row TP divergence observed in the
[R5 diagnostic](../acceptance/hybrid-spark-v41-review-20261113/lookahead-nonblocking-r5/FAILURE.md).
The optional shared-memory request exchange uses 32 fields for this header.
Enabling lookahead also prevents
`rightsize_verify` from falling back to a current-cap D2H read. Pool generation,
request/prefix ownership, retraction and consume-once cycle checks guard reuse;
prefill and uncaptured acceptance invalidate it. The three-entry pinned ring
never waits to reclaim an entry. A full ring drops only the optional host hint;
every TP rank still produces and reuses the exact-prefix GPU cache. Each
transfer reads a private device snapshot rather than the mutable cache row.

The [nonblocking lookahead acceptance](../acceptance/hybrid-spark-v41-review-20261113/lookahead-nonblocking/README.md)
completed 484 formal DeNovoSWE requests on one eight-H200 allocation. Against
exact synchronous cap rightsizing, decode throughput fell from 357.480 to
349.935 token/s (−2.111%; source-cluster 95% interval −3.636% to −0.673%).
Only 52 of 24,180 non-cold committed rounds had a ready hint, authorizing 39
six-row downgrades; the wide-graph share rose from 2.667% to 8.034%.
The flag remains off by default. Each rank passed 18 module checks; both probes
had identical TP cache and graph choices, and all 12 nsp evaluations completed.
Source-confidence timing and numerical paths have not been independently
ablated. Failed attempts and their cross-rank AV evidence are retained.
Earlier fixed-budget lookahead pilots used a blocking event wait and do not
establish performance for this revised implementation.

Cached CUDA batch-one extension proposals with a full budget and zero slot
price use a single Triton kernel. It writes the anchor/history length, selects
the extension, evaluates survival, builds verify IDs and CSR, and stages the
epilogue's draft tokens into reusable buffers. The host tier reuses the same
CSR. Other cases retain the proposal graph or eager path. The isolated H200
benchmark reduced cached proposal time from 0.12450 to 0.01708 ms; its full-model
comparison reduced the proposal GPU span from 0.15021 to 0.00589 ms. At the
frozen 64K prefix, mean cycle time fell from 12.29011 to 12.09317 ms and event
decode throughput rose 1.63%. Three unprofiled passes gave a separate log-based
decode estimate of +0.42% and prefill-inclusive throughput of +0.34%. These
figures compare the two Hybrid implementations on that prefix; they do not
establish a stable improvement over DSPARK across the full context range.

`mode: extension` preserves the five-token MTP chain and appends an n-gram tail
only when the n-gram contains that complete prefix. It avoids replacement based
on an overconfident fitted value. The default remains `mode: hybrid`.
Without a fixed budget, the adapter keeps native AV's host graph tier, consumes
its device-side caps, and updates price/budget scalars on proposal graph replay.
The default does not read those caps back for graph admission. Experimental
`rightsize_verify: true` reads one final cap only when AV chose a wide tier for
a single request with DP attention disabled. A cap at most six selects the
six-row graph without reallocating budget or changing candidates. Narrow AV
rounds have no extra host transfer. The flag requires compact verification and
defaults to false pending same-allocation throughput measurements; the new wait
may cost more than the narrower target saves. See the
[tier experiment](../acceptance/hybrid-spark-v41-review-20261113/tier-optimization/README.md).
CUDA float32 single-chain AV allocation counts admitted survival positions in
one Triton kernel, including device budgets. Hybrid cap intersection and CSR
construction also share one kernel. Both preserve the original thresholds and
budget decisions; CPU allocation retains its reference path. The isolated
[H200 gate](../acceptance/hybrid-spark-v41-review-20261113/tier-fused-gate-r1/RESULTS.md)
covers boundary values, strided survival inputs and changing graph inputs.

The H100 module comparison reduced proposal + layout wall time from about
1.18–1.23 ms to 0.132–0.133 ms at batch 1/4 and 8K/32K/64K contexts. This
excludes model forwards, TP and HTTP; full serving performance is a separate
gate. The full-model before/graph comparison completed 18 DeNovoSWE prefix
continuations: output throughput was 66.52/64.98 tokens/s and exact outputs
matched on 12/18. Original baselines across repeated runs also matched only
11–12/18, so the source of the differences remains unresolved. Strict equality
has not passed, and these results do not establish end-to-end acceleration.
Implementation, input fingerprints and validation scope are in the
[optimization report](../acceptance/hybrid-spark-v41-opt-20261113/README.md).

The subsequent same-allocation eight-H200
[stage and kernel profile](../acceptance/hybrid-spark-v41-opt-20261113/profile/README.md)
identifies target verification as the dominant decode cost. At a frozen 64K
DeNovoSWE prefix, proposal-graph Hybrid takes 13.2525 ms/cycle and 12.0019 ms
in verification (medians); the mean per-cycle verify fraction is 90.77%.
Proposal/layout CPU submission falls from 1.246 to 0.055 ms, while cycle time
differs by only about 0.080 ms because CPU submission overlaps GPU execution.
About 89% of unprofiled Hybrid cycles select a six-row cap but still execute a
sixteen-row target forward. Actual short-width verification, small-row MoE/mHC
kernels, and the long-context indexer are the next optimization targets.
The subsequent compact integration and its separate correctness/performance
gates are recorded in
[compact acceptance](../acceptance/hybrid-spark-v41-compact-20261113/README.md).
The pilot executes six rows in 131/144 observed cycles. At 64K, target-forward
median falls from 12.0044 to 10.5984 ms, but cycle median falls only from 13.2892
to 12.9167 ms; mean and p90 cycle latency do not improve. Preparation, external
scatter and cap D2H expose additional costs. Unprofiled throughput is mixed,
and exact outputs match on only 1/9 prefixes in each request order. Compact
remains off by default and has not passed full-model acceptance.
The attribution results above do not establish an equivalent-output speedup.

Apply the bundle only to the pinned SGLang revision. The default invocation
checks every input hash; `--execute` applies it and verifies all output hashes.
An already applied bundle is accepted, while partially applied or unfamiliar
sources fail before mutation:

```bash
python -m specforge.hybrid.runtime_patch \
  --root /sgl-workspace/sglang \
  --bundle patches/sglang/v41-hybrid-spark-38d9e4a3fe
python -m specforge.hybrid.runtime_patch \
  --root /sgl-workspace/sglang \
  --bundle patches/sglang/v41-hybrid-spark-38d9e4a3fe --execute
```

After calibration, save an explicit Hybrid configuration, for example:

```json
{
  "mode": "hybrid",
  "calibrator": "/shared/ngram-calibrator.json",
  "extra_budget_per_request": 15,
  "slot_price": 0.0
}
```

Set `SGLANG_DSPARK_HYBRID_CONFIG` to that file when launching the existing V4.1
DSPARK serving recipe. Keep `--speculative-dspark-block-size 5`, the original
checkpoint. The n-gram branch uses greedy target sampling. The adapter resolves target verification
capacity to sixteen without increasing the trained draft horizon. The acceptance
recipe also sets `SGLANG_DSPARK_USE_GREEDY_DRAFT=1` and
`SGLANG_RAGGED_VERIFY_MODE=static`. Static Hybrid retains the checkpoint's trained
confidence head; ordinary static DSPARK still skips it. Missing confidence
weights are rejected by the native loader. This recipe is an experimental
correctness gate; it does not establish AV budget performance.

## Calibration

Generate target-only greedy trajectories through native `nsp eval`. Input JSONL
contains fixed `input_ids`; request receipts also retain exact `output_ids`.
Fit on a separate split before measuring Hybrid:

```yaml
traces: /shared/nsp/runs/ev_ID/attempts/0001/requests.jsonl
temperature: 0
provenance:
  target: sha256-of-official-target-config-json
  tokenizer: sha256-of-official-tokenizer-json
  runtime: pinned-SGLang-and-overlay-sha256
  dataset: calibration-prompt-set-sha256
ridge: 0.001
validation_fraction: 0.2
# Optional explicit grouping key; missing values fail validation.
# group_field: provenance.instance_id
seed: 42
```

```bash
nsp --root /shared/nsp calibrate -c calibration.yaml --plan
nsp --root /shared/nsp calibrate -c calibration.yaml --foreground
nsp --root /shared/nsp results ca_ID --json
```

This trains only 22 logistic coefficients, including one intercept per draft
position. Traces are frozen with the Run. The artifact records n-gram rules,
input identity, source-group split, log-loss, Brier score and reliability by
match length. Default group identity prefers instance_id, source_id and
trajectory_id before sample/id; requests with shared source groups cannot
cross the train/validation boundary. NumPy replay scans each frozen trajectory
without rebuilding Torch histories at every position. It does not recalibrate the
native MTP confidence head or establish generalization on editing benchmarks.

## Evaluation

```yaml
metrics: [al, performance]
serving:
  url: http://127.0.0.1:30000
  protocol: native
  model: deepseek-v4.1-flash
  checkpoint_field: model_path
  prompts: /shared/heldout-input-ids.jsonl
  temperature: 0
  max_new_tokens: 256
  concurrency: 4
  warmup_requests: 2
  expected_server_args:
    speculative_algorithm: DSPARK
    speculative_num_draft_tokens: 16
```

Run target-only, baseline DSPARK, and Hybrid sequentially on the same hardware.
Compare token IDs first, prove actual commits longer than six emitted tokens,
and only then compare throughput. Target-only requests use `[performance]`;
they never fabricate AL. Performance covers nonstreaming end-to-end HTTP wall
time, excludes warmup, and includes output-token throughput and request latency.
AL remains total emitted tokens / actual verifier cycles.

The completed Hybrid-only run reused validated target/DSPARK receipts from the
preceding allocation. Its 3235 output tokens across 245 measured verifier cycles
give AL 13.2041. There were 200 commits beyond six emitted tokens, including 188
followed by another decode cycle; the maximum was sixteen. These establish the
long-commit path on the tested engineering prompts. Cross-allocation throughput
comparison is disabled, and the small copy-heavy suite does not establish a
representative workload speedup.

The 64K acceptance entrypoint is `long_context_acceptance.py` in the same
acceptance directory. It uses 65535/65536/65537 input tokens, a 69632-token
server context, 98304 total token capacity, 4096-token chunked prefill, one
concurrent request and up to 512 output tokens. Each input length covers a
nearby source copy, a source copy before the long reference context, repetition,
and a thinking request. All three modes run in the same allocation with the
same frozen prompts. The existing short-suite calibrator is reused explicitly;
these inputs do not establish long-context calibration quality.

For real DeNovoSWE data, supply `--prompts` and `--dataset-manifest` together.
`prepare_denovo_prompts.py` selects 16 distinct validation instances from the
frozen dataset revision `a9c33019adbcd00c93e4fdd47c9dc3e4b851d35f`, using a
fixed hash order before any model or n-gram measurement. It re-encodes the
complete trajectories with the official V4.1 renderer/tokenizer and checks
their full token and supervision-mask hashes against the historical manifest.
Each input is the original prefix `[0, cut)`, ending at the nearest supervised
assistant continuation to 65536 within 2048 tokens. There is no filler or
replacement chat template. These are partial assistant continuations, including
possible reasoning or tool-call content, rather than new chat turns.

The frozen pilot has 14 inputs of 65536 tokens and one each of 65494 and 65522.
All variants use the same inputs and allocation, with the serving profile above.
Long commits are counted without requiring that real data contain a match;
strict three-way greedy output equality remains a separate gate. This serving
pilot measures acceptance and end-to-end request performance, not SWE task
success. Its short-suite calibrator is unchanged. The earlier synthetic 64K
allocation was cancelled before model evaluation.
Two frozen prefixes precede a recorded EOS. If serving also finishes during
prefill, these requests remain in performance and equality checks, while AL is
computed only for requests with observed verify cycles. The result records this
population explicitly; a zero-cycle request has null individual AL.

The DeNovoSWE pilot completed on 2026-11-13 (Asia/Shanghai), Run
`b3a6524a-4a2b-47b5-97a7-9db1b306ede4`, source
`f338f2107391f52393474c4605bc009a2ae12d02`, using eight H200 GPUs. All three
nsp evaluations succeeded, with 16 measured requests and a separate warmup in
each mode. The two EOS inputs completed during prefill in every mode.

| Mode | Verified-request AL | Verify cycles | All output tokens | HTTP wall seconds | Output tokens/s | p50 seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target | — | — | 5674 | 127.35 | 44.56 | 8.54 |
| DSPARK | 4.1933 | 1335 | 5600 | 101.04 | 55.42 | 6.38 |
| Hybrid | 4.3083 | 1307 | 5633 | 103.33 | 54.51 | 6.53 |

Hybrid's AL is 2.74% higher, while measured output throughput is 1.64% lower
than DSPARK. These times include complete 64K prefill with radix caching
disabled. They are descriptive measurements of outputs that differ, not an
equivalent-output speedup. Hybrid committed more than six tokens in 81 cycles;
77 were followed by continued decoding, with a maximum of 16. Verified decode
contexts span 65537–66047 tokens.

Strict equality failed: target/DSPARK match on 5/16 requests, target/Hybrid on
5/16, and DSPARK/Hybrid on 6/16. No samples were replaced. This run does not
resolve the cause of the token differences, and does not establish lossless or
production-ready serving. The managed GPU job and sole replica ended `Failed`
after that gate; controller and observer parents/replicas ended `Succeeded`.
No active resources remain. Exact request outputs, cycles, independent pooled
analysis and terminal receipts are preserved under
`acceptance/hybrid-spark-v41-20261112/denovo64k-r1-*`.

The context sweep uses `prepare_denovo_prompts.py --cohort-manifest` with that
same frozen set of sixteen validation trajectories. It selects one original
prefix per trajectory per 8192-token interval from 0–8K through 64–72K, nearest
the interval midpoint (64K for the final interval). Eligible continuations have
at least 128 recorded supervised assistant tokens remaining. The 512-token
generation budget stays within the interval and the 69632-token server context.
No other instance replaces a missing continuation. The frozen sweep contains
121 requests, with per-bin counts 2/9/15/16/16/16/16/16/15 and 23 documented
exclusions. Early bins therefore represent fewer trajectories.

`analyze_denovo_results.py` pools each native verify cycle by its actual starting
context in 8K intervals. Initial prefill output is attributed to the first
verify cycle's interval; prefill-only requests remain outside AL. Empty bins
retain null AL, and counts sum back to the overall native and HTTP receipts.
Per-bin performance uses total output tokens divided by the sum of observed
HTTP request durations at concurrency one, including prefill.

The completed sweep used source `0ec794c` and managed Run
`dd123141-399a-4d23-a83d-b3f2e6d771d5`. All three modes completed 121 requests
on one eight-H200 allocation. Overall DSPARK/Hybrid AL was 4.1517/4.2630
(+2.68%); HTTP output throughput was 100.42/99.40 tokens/s (-1.02%). Hybrid's
AL change was +9.96% at 56–64K, +6.46% near 64K and -3.27% at 24–32K.
Target/DSPARK, target/Hybrid and DSPARK/Hybrid matched only 11/121, 10/121 and
14/121 exact outputs, respectively, so these are descriptive measurements
over different continuations. Strict equivalence remains unresolved. All
resources are terminal; the per-bin counts, actual context ranges, equality
rates, plot and receipts are in the
[context-sweep report](../acceptance/hybrid-spark-v41-20261112/denovo-ctx8k-r1-report.md).

A subsequent two-prefix diagnosis reproduced nonrepeatable T=0 outputs within
the same target-only server. Synchronizing probes localized the first output
differences to target logits, including original-Hybrid repeats with identical
verify candidates, prefix lengths, caps and rows. Observed native/Torch argmax,
acceptance, commit and HTTP output assembly agreed. This identifies a forward
or model-state issue; it does not identify the responsible operator, exclude
KV-value errors, or resolve every earlier long-context difference. Strict
output equality remains required. See the
[diagnosis and raw receipts](../acceptance/hybrid-spark-v41-opt-20261113/divergence/README.md).

Serving-only evals freeze prompts and record an external checkpoint metadata
identity (config/index content hashes and weight-file size/mtime inventory).
They do not copy the server's large model directory. This inventory is not a
full weight-shard content hash. Offline evaluation keeps its existing complete
checkpoint snapshot behavior.

The adapter checks target config/tokenizer hashes against the fitted artifact.
For a batch containing non-greedy target requests, the adapter skips n-gram
selection and keeps the deterministic native MTP proposal. This records
`non_greedy_batch` as the fallback reason instead of raising from decode.
The native greedy-draft setting remains required. Real sampling-distribution
acceptance has not yet been measured.

The engineering acceptance harness and receipts are in
`acceptance/hybrid-spark-v41-20261112`. Kernel checks and protocol fixtures do
not replace native-model E2E, distribution checks at nonzero temperature, or
representative calibrated throughput benchmarks.

The first independent CUDA gate passed on an H100 80GB with torch 2.10,
Triton 3.6 and CUDA 13: 270 suffix-scan comparisons, 12 CUDA graph replays,
54 chain-selection scenarios, 331 budget allocations and four committed-history
write replays. It exercised 8K, 32K and 64K histories, including batch 129.
The tested scan, selection and history kernels match the current source hashes;
the native SGLang integration has a separate acceptance gate. Environment,
source fingerprints, results and resource-release receipts are in the
[Northjob report](../acceptance/hybrid-spark-v41-20261112/northjob/README.md).

The independent H200 gate also passed native SGLang acceptance and output
assembly with 256 rejection/cap cases for each prefix-length dtype, four
fused-argmax cases and commits up to sixteen tokens. Ring-address checks covered
51 cases at each of sizes 128 and 1024. The official model configuration kept
MTP at five and the target verifier at sixteen. These checks use synthetic logits;
the native-model gate separately checks output IDs and continued decode after a
long commit. Full results and current model-gate status are in the
[acceptance report](../acceptance/hybrid-spark-v41-20261112/README.md).
