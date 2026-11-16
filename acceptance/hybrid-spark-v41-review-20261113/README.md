# Review-driven native V4.1 performance work

The [AV tier follow-up](tier-optimization/README.md) completed 484 measured
requests in ABBA order, plus a separate 242-request kernel-fusion comparison.
Selective final-cap rightsizing removes all 1,556 short-cap wide rounds;
wide-graph share falls from 8.832% to 2.544%. Decode changes by +0.548%
(source-cluster 95% interval −0.973% to +1.962%). Fusing single-chain cap
counting and cap/CSR construction independently changes decode by +0.344%
(−1.785% to +2.924%); these allocation-specific gains cannot be added.
Rightsizing remains opt-in because steady round time did not improve.
All model/module jobs and replicas are terminal, 1,223 artifact fingerprints
passed, and the 393-case H200 kernel gate passed. Numerical differential
acceptance remains deferred at the user's request.

The [new-calibrator throughput comparison](calibrated-perf-r1/RESULTS.md) is
complete: 121 DeNovoSWE prefixes × three variants × three repeats on one H200
allocation (1,089 measured requests). New versus old calibration improves
steady decode by 0.68% (source-cluster 95% interval −0.08% to +1.57%) and
HTTP throughput by 0.65%; new calibration remains 1.22% below native DSPARK in
steady decode. The four unseen sources improve by 1.22% with a −0.19% to +3.07%
interval. This does not establish a stable decode speedup. All 18 nsp evals
succeeded; the outer GPU job failed only in the final CPU summary, which was
recovered offline with the original measurement source unchanged. All five
platform jobs and replicas are terminal; 1,715 file hashes and the original
archive hash passed verification.

The user requested performance first and paused differential research. This
experiment has no shadow differential or cross-run token-equality gate.

Implemented from the review:

- `mode: extension` keeps the five-token MTP prefix unless the n-gram contains
  it completely and adds a longer tail.
- `lookahead_verify` scans the next prefix after graph-contained acceptance,
  includes the known bonus, caches the n-gram by request slot and copies its
  length on a dedicated stream. Tier selection overlaps that copy with the
  following MTP draft, then chooses six or conservatively sixteen target rows.
- Fused compact input packing and logits/hidden scatter can run together with
  graph-contained acceptance and native KV injection.
- Native AV retains its host tier and synchronized device caps, with mutable
  graph price/budget scalars. Sixteen requested-M SPS probes have been measured
  at nine context lengths; a separate nine-request real AV run successfully
  switches budgets 5/15 and graph tiers 6/16 without simulation or force commands.
- Sampling batches fall back to deterministic native MTP. Offline calibration
  uses vectorized replay, source-group isolation and reliability diagnostics.
  Neither change adds a performance claim to this serving pilot.

[r1 source receipt](r1/preparation.json):
`9615752d597d1ad43ee94f0189e782351915f3dd`, one 8×H200 allocation, TP8/EP8,
concurrency one. The same nine frozen DeNovoSWE prefixes cover 6.7K–64K in
8K context bins, T=0, seed 42, real EOS and at most 256 output tokens.
Server order is DSPARK → lookahead → lookahead → DSPARK; each server runs
three unprofiled passes (forward/reverse/forward), sixteen event-timed cycles
per bin and, for the first pair, a bounded 64K CPU/CUDA trace. Requests use
`nsp eval`; the platform run uses managed prepare/submit/reconcile.

The [r1 results](r1/RESULTS.md) and [analysis](r1/analysis.json) are complete.
All three jobs and replicas succeeded; 2,113 per-file SHA256 checks passed.
Average target rows fell to 7.42 (247/288 six-row cycles), but event decode
throughput only matched DSPARK (356.68 vs 356.65 tokens/s). Three unprofiled
passes give a separate rounded-log decode estimate of +0.35%; pooled end-to-end
throughput including prefill fell 1.35%. These results do not establish a stable
speedup. The analyzer joins event
indices to native committed-token deltas and reports decode tokens/s for those
same cycles. Discarded overlap forwards contribute time and zero output.
End-to-end throughput including prefill is reported separately. It also retains
actual target-row counts, graph use and per-rank timing ranges.

The follow-up [r2 source](r2/preparation.json), `04f0e497d120fb677fbed2cea59eafe60d9030ac`,
specializes cached batch-one extension proposals with a full budget and zero
slot price. One Triton kernel writes the anchor, selects the chain, evaluates
survival, creates verify IDs/caps/CSR and stages the native epilogue's draft
tokens into reusable buffers. Tier selection reuses that CSR instead of
clamping and constructing it again. Other policies retain the existing graph
path. The completed same-allocation 64K comparison loads r1 as the reference,
then r2, with three unprofiled repeats and bounded event/trace captures. An
isolated cached-proposal benchmark runs before model loading. The H200 result
reduced proposal time from 0.12450 to 0.01708 ms (86.3%). The
[full-model r2 results](r2/RESULTS.md) reduced the proposal GPU span from 0.15021
to 0.00589 ms and mean cycle time from 12.29011 to 12.09317 ms. Event decode
throughput rose 1.63%; the three-pass unprofiled scheduler estimate rose 0.42%,
and pooled throughput including prefill rose 0.34%. All jobs/replicas succeeded;
440 per-file SHA256 checks passed. The GPU smoke checks shapes,
finite values and cap ranges without comparing outputs across implementations.

[Local checks](local-validation.json): 25 CPU tests passed; the final sixteen-file
native patch passed pristine preflight, application and idempotency. The new
analyzer was exercised on 288 archived event cycles and two traces, including
a discarded overlap forward and a capture spanning continuation requests.

```bash
python3 acceptance/hybrid-spark-v41-review-20261113/analyze_perf.py \
  acceptance/hybrid-spark-v41-review-20261113/r1/artifacts/run/full-model \
  --output acceptance/hybrid-spark-v41-review-20261113/r1/analysis.json
```

This is a small performance pilot. It does not establish numerical equivalence,
SWE task success, calibrated selection quality or performance at higher batch
sizes. Production defaults remain unchanged.

Review follow-through:

| Review concern | Implemented / measured scope |
| --- | --- |
| Overconfident chain replacement | Extension policy preserves the complete MTP prefix. Representative DeNovoSWE calibration completed through four source-separated nsp fits; fork aliases share a fold. General text and MTP STS remain open. |
| Fixed sixteen-row verification and cap D2H | Batch-one lookahead caches the next scan and overlaps its pinned length copy with MTP; six/sixteen-row graphs are measured in r1. Native AV retains its planner tier and mutable device price/budget. The 432-cell SPS sweep, native loader/planner checks and nine-request real AV integration run are complete. Multi-concurrency and matched baseline speedup remain unmeasured. |
| External accept/commit | Native in-graph acceptance and KV injection run together with fused I/O. Differential verification is paused at the user's request. |
| Sampling terminates the service | Non-greedy batches select native deterministic MTP; a real T=0.7 request completed 32 tokens and the following greedy request completed 32 tokens. Native telemetry attests the fallback reason. Mixed-batch sampling remains unmeasured. |
| Measurement hides decode cost | Event output counts are joined to those same native cycles. Three complete unprofiled passes add a separate scheduler-log estimate; prefill-inclusive throughput stays separate. |
| Missing decision telemetry | The 121-prefix acceptance run audited 24,571 committed cycles against native decision records, including source/length/cap/survival for Hybrid. Uncommitted overlap tails were excluded. Static DSPARK does not export survival. |
| Scan follows pool capacity | The scan accepts a scheduler-known length bound. The captured lookahead scan still uses the pool bound; high-concurrency scaling remains unmeasured. |

The [full acceptance run](acceptance-r1/RESULTS.md) is complete: 121 frozen
prefixes per variant, 16 DeNovoSWE instances, 3,659–65,825 input tokens, real
EOS and at most 512 output tokens. On the same allocation, actual-cap draft
acceptance was 61.76% for DSPARK and 60.21% for Hybrid; nsp AL was 4.082 and
4.328 (+6.03%). Hybrid's native nominal acceptance was 22.26%, because its
fifteen proposed slots per cycle include unused narrow-tier slots. The report
retains both denominators and true native-cycle 8K bins. Of 2,456 wide Hybrid
graph cycles, 1,803 had cap <= 6 (73.41%); the conservative ahead-of-time
selection still pays wide costs on short candidates. Decision telemetry adds
D2H, so this run makes no performance claim. All jobs and replicas succeeded;
472 files were recovered with 471 per-file SHA256 checks.

[Representative calibration](calibration/source-dedup/README.md) uses 121 real
target-only greedy traces and fifteen canonical source groups. Four-fold OOF
expected accepted drafts changed from 9.988 to 6.123 (observed 6.179), and S5
from 0.699 to 0.470 (observed 0.475). The loadable artifact is the preselected
fold-zero model, with eleven training and four held-out sources; the OOF scores
come from four distinct fits. It is not an all-data refit or independent serving
quality test.

[AV collection and real AV integration](av-cost/RESULTS.md) are complete for
batch one. The `3d5df4a` cost source ([preparation](av-r3/preparation.json))
completed all 432 cost requests with 117 steady
steps per cell, producing nine per-context tables and one equal-bin table.
Per-context holdout median/P95 relative error is 0.15%/0.68%; equal-bin error
is 1.70%/4.19%. The equal-bin fitted M6/M16 cost is 11.659/13.075 ms per host
step, a 12.15% width premium. These are batch-one host cadence measurements,
not GPU spans or acceptance results. The nine length samples represent three
source instances.

The real AV source is `2b67c2e`, managed UUID
`7b88997b-f941-4e0c-acb0-ede2028b2c0a`, GPU `j-1794583073-801878`.
The actual-only run reused and rechecked all 432 frozen costs. Nine real-EOS
requests produced 4,268 output tokens in 1,056 committed verify cycles
(nsp AL 4.042). Native budgets switched between 5 and 15, and graph tiers
between 6 and 16. Fresh worker/planner defaults, no actual-phase force commands,
disabled simulation and native predicted cost/theta attest adaptive execution.
Actual-cap acceptance was 3,228/5,530 (58.37%); native nominal acceptance
was 20.38% using fifteen proposed slots per cycle. Six-row graphs accounted
for 968/1,056 cycles (91.67%). Of 88 wide cycles, 63 had cap <= 6 (71.59%),
so lagged tier selection still pays wide costs for short chains. After
excluding seven uncommitted overlap tails, the 882 same-budget steady host
intervals have median/P95 prediction error of 1.72%/7.65%.
This uses the new calibrator, a separate allocation and nine length samples;
it does not establish a matched speedup or an AL improvement over the earlier
121-prefix run.

Control ACK typing, unsupported HTTP null reset and native startup warmup
timing were fixed in the driver, with failure receipts retained. r5's truncated
platform-log chunk was recovered by a CPU-only read of frozen files; the whole
original archive SHA and 414 per-file hashes match. All four jobs and their
replicas succeeded and managed reconciliation is recorded
([r5 resource receipt](av-r5/resource-receipts.json)). Earlier attempts are
terminal too: [r2](av-r2/resource-receipts.json),
[r3](av-r3/resource-receipts.json), [r4](av-r4/resource-receipts.json).

The [review status ledger](REVIEW_STATUS.md) records remaining scope explicitly.
