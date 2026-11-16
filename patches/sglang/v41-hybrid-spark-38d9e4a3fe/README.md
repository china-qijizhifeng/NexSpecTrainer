# Native DeepSeek V4.1 Hybrid Spark

This bundle targets SGLang `38d9e4a3fe4a493b0ae468477a274e83defda81a`.
It separates the unchanged five-query native MTP from the sixteen-query target
verification capacity. It also includes the historical native draft window/ring
fix, so W128 uses the pool's actual attention window. Install this bundle on
the pristine image source, before other experimental instrumentation.
The manifest pins each image file's exact content; the shared-memory source
retains the image's `SGLANG_Q35MF_EDGE_SHM_SYNC` environment switch names.

```bash
python -m specforge.hybrid.runtime_patch --root /sgl-workspace/sglang \
  --bundle patches/sglang/v41-hybrid-spark-38d9e4a3fe
# Repeat with --execute after the all-file preflight passes.
```

Launch the ordinary native DSPARK server with the official checkpoint, block
size 5, and `SGLANG_DSPARK_USE_GREEDY_DRAFT=1`. Set
`SGLANG_DSPARK_HYBRID_CONFIG` to an absolute JSON path. The resolver selects
verify width 16; do not change the MTP checkpoint block size. NexSpecTrainer
must be available on PYTHONPATH for every worker rank.

```json
{
  "schema_version": 1,
  "model_horizon": 5,
  "min_match": 5,
  "max_match": 15,
  "max_draft": 15,
  "mode": "hybrid",
  "contains": true,
  "slot_price": 0.0,
  "extra_budget_per_request": 15,
  "draft_graph": true,
  "fused_verify": false,
  "compact_verify": false,
  "fused_verify_io": false,
  "lookahead_verify": false,
  "calibrator": "/shared/nsp/runs/ca_ID/attempts/0001/ngram-calibrator.json"
}
```

`mode: mtp` measures the additional scan/history overhead while forcing the
original MTP chain; `mode: ngram` uses an anchor-only step if no match exists.
`mode: extension` keeps MTP unless the n-gram contains all five MTP tokens and
adds a longer tail; this mode does not use the fitted value to replace MTP.
`extra_budget_per_request` optionally fixes a batch-wide extra-token budget
(the count excludes anchors), overriding native adaptive budget sizing.
Fixed-budget runs use the configured `slot_price`. Without a profiled SPS table
this is a fixed policy, not a measured adaptive-verification speedup. `uncalibrated_acceptance`
may replace `calibrator` only for explicit smoke tests.

The adapter accepts native V4.1 and single-node tensor parallelism;
CP, attention DP, PP and disaggregated prefill are rejected. Draft model graphs
remain five-wide. A batch containing a non-greedy target request falls back to
the original deterministic MTP chain and records `non_greedy_batch`.
Selection has a separate reusable CUDA Graph with device-side price and budget.
`lookahead_verify: true` requires compact and fused verify and supports native
AV as well as fixed budgets at batch one. After commit, a captured scan caches
the next exact prefix; TP0 polls its pinned length copy without waiting. Its
decision rides the scheduler's existing request-size header, so TP peers use
one graph shape without another collective. Unknown or unfinished hints retain
the native AV tier, and never fall back to a current-cap host read. The header
also carries a completed source confidence row and relay generation: native AV
computes budget/price from the same CPU bits on every rank. Rank-local confidence
or copy readiness must not select different target collective shapes. Unready
or invalid snapshots take native's no-history path. The shared-memory request
exchange has a 32-field row for the extended unsigned header. Prefix/slot
generation, retraction and cycle checks guard cache reuse. The patch therefore
also pins the scheduler, request receiver and shared-memory exchange sources.
The target epilogue accepts the selected sixteen-wide chain with dynamic caps,
including the cap-position bonus, and commits Hybrid history in the graph.
Native hidden-to-draft KV injection retains its original ownership and gates.
`draft_graph: false` selects the eager proposal comparison path. `fused_verify`
defaults to false; the restored fused path remains experimental after the
full-model token equality gate failed.
`compact_verify: true` enables experimental six/sixteen-token target tiers.
Engram uses packed request boundaries and the device-side valid row count, so
graph replay can change caps without reusing capture-time history offsets.
Verify does not commit Engram history; native acceptance retains that ownership.
Graph staging also refreshes request starts, and tier padding may exceed a live
batch's full stride while real candidates remain bounded by that stride.
Sparse attention maps packed rows through the same request boundaries, masks
padding to the reserved zero slot, and prepares low-ratio request metadata once
per forward rather than repeating a fixed sixteen-row mapping in each layer.
Compact and fused acceptance can be evaluated independently. Keep compact off
for normal serving until the full-model token and performance gates pass; see
the [compact acceptance](../../../acceptance/hybrid-spark-v41-compact-20261113/README.md).
The eight-H200 pilot completes real compact graph replay and 26 nsp evaluations,
but fails strict output equality (1/9 prefixes match). Lower target-forward
latency does not yield a stable end-to-end throughput gain; mean and p90 cycle
latency also remain unimproved. This flag remains experimental and defaults off.
`fused_verify_io` optionally fuses compact window packing and paired
logits/hidden scatter without changing acceptance arithmetic. It requires
compact verification, supports fused acceptance, and defaults off. Full blocks
can reuse their existing layout. Ordinary fixed-budget compact admission still
reads the cap vector. See the [I/O fusion experiment](../../../acceptance/hybrid-spark-v41-fusion-20261113/README.md).
The optional three-entry length-copy ring never waits for an entry. Ring
exhaustion drops the host hint while retaining the GPU cache on every TP rank.
Each transfer uses a private device scalar snapshot. The completed 484-request
same-allocation comparison measured −2.111% decode throughput versus exact
synchronous cap rightsizing; only 0.215% of non-cold rounds had a ready hint.
This flag remains off by default. See the
[nonblocking experiment](../../../acceptance/hybrid-spark-v41-review-20261113/lookahead-nonblocking/README.md).
Request history reads only prompt + committed output + current anchor once.
Selection and budget allocation stay on the GPU. Native AV keeps the planner's
host tier and synchronized device caps without another cap-vector D2H. Prefill copies only appended chunks for an unchanged request
and reseeds on slot ownership, prefix-array or retraction changes. Existing delayed confidence
relay carries *survival directly*, and the budget planner does not cumprod it
again. Dynamic slot price uses the preceding host decision and profiled marginal
step cost. Calibration and performance claims require real serving validation.

Use `nsp eval` with `protocol: native`, `metrics: [al, performance]`, bounded
`concurrency`, and fixed `input_ids`. Target-only uses `[performance]` and
`checkpoint_field: model_path`. `nsp calibrate` fits the n-gram estimator from
T=0 request receipts; it splits by source group and labels only positions through
the first rejection. See `docs/hybrid-spark.md` for the workflow and evidence.
