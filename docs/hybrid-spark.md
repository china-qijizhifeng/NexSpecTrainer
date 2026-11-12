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
checkpoint and greedy target sampling. The adapter resolves target verification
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
seed: 42
```

```bash
nsp --root /shared/nsp calibrate -c calibration.yaml --plan
nsp --root /shared/nsp calibrate -c calibration.yaml --foreground
nsp --root /shared/nsp results ca_ID --json
```

This trains only 22 logistic coefficients, including one intercept per draft
position. Traces are frozen with the Run. The artifact records n-gram rules,
input identity, split, log-loss and Brier score. It does not recalibrate the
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

Serving-only evals freeze prompts and record an external checkpoint metadata
identity (config/index content hashes and weight-file size/mtime inventory).
They do not copy the server's large model directory. This inventory is not a
full weight-shard content hash. Offline evaluation keeps its existing complete
checkpoint snapshot behavior.

The adapter checks target config/tokenizer hashes against the fitted artifact.
The first runtime version accepts greedy targets only; nonzero temperature
requires separate calibration and sampling-distribution acceptance.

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
