# Native V4.1 Hybrid Spark acceptance

This suite targets SGLang `38d9e4a3fe4a493b0ae468477a274e83defda81a`
and the official DeepSeek V4.1 Flash-1017 model. H100/H200 kernel gates and the
native Hybrid model/long-commit path passed. Strict target-only output equality
failed on one reasoning request. All GPU acceptance runs have
immutable managed Run records. Serving evaluation and calibration use `nsp`.

The final engineering attempt used source
`2b6a293637efc40d2834a21af6c87580b13f9498` on eight H200, TP8/EP8. All seventeen
Hybrid measured requests and four diagnostic evaluations succeeded. Hybrid
matched the frozen r4 DSPARK baseline token-for-token on 17/17 requests and
target-only on 16/17. In 245 actual verifier cycles it emitted 3235 tokens
(AL 13.2041), with 200 commits longer than six tokens, 188 followed by another
successful decode cycle, and a maximum commit of sixteen. The three-way gate
remains failed because the reasoning request differs at output index 51.
Baseline receipts came from the preceding allocation, so these results do not
support a throughput speedup claim. See [full-r5-analysis.json](full-r5-analysis.json)
and [full-r5-failure.json](full-r5-failure.json).

## Completed gates

- CPU scan passed 135 independent cases for both prefix-length dtypes;
  chain selection passed 54 scenarios and 331 prefix-budget allocations.
  The native CPU cycle observer also rejected four corrupted receipts.
  See [cpu-protocol/manifest.json](cpu-protocol/manifest.json).
- Detached `nsp` Runs passed the real HTTP protocol fixture with eight measured
  requests, two separate warmups and peak concurrency four. The serving stage
  retained external checkpoint identity without copying weights. Missing cycle
  telemetry, malformed token output, warmup calibration and sampled calibration
  failed as expected. These fixtures establish protocol behavior, not model
  throughput or calibration quality. The corrected native-seed fixture is in
  `cpu-protocol/native-seed-corrected/`; nsp tests passed 16/16 after the fix.
  `native-sampling-contract.json` records the pinned SGLang parser's rejection
  of `seed` and successful parsing of all 41 corrected request settings.
- H100 n-gram scan, selection, history writes and CUDA graph replay passed on BP Dev;
  see the [independent H100 report](northjob/README.md).
- YiCloud H200 module Run `1aeaa3c1-a709-4045-b45f-9e65662e3a2f`,
  Job `j-1794475750-48378`, source `3c6626db72e6688943457a38043de4102f73a747`:
  parent and sole replica Succeeded; managed terminal reconciliation recorded
  `2026-11-12T09:33:13.838922+00:00`. Evidence: `kernel-artifacts/`.
- The H200 module gate passed 135 independent scan fixtures for both int32/int64
  prefix lengths, 12 graph replays, 54 selection cases and four history-write
  replays. Eager warmed scan calls measured about 0.036–0.037 ms at 8K/32K/64K
  histories and batches 1/4; these timings include eager calls and allocation
  after compilation, rather than isolated kernel execution or serving throughput.
- The native SGLang accept/commit gate passed 256 cases per prefix dtype plus
  four fused-argmax cases, with a maximum commit of 16. Ring addresses passed
  51 prefix/commit cases at ring sizes 128 and 1024. This checks real kernels
  with synthetic logits; it does not establish model-output or KV-content parity.
- The runtime patch applied all nine pinned files and official config resolution
  kept the trained MTP horizon at five with target verify capacity sixteen.
  This Run used patch SHA-256
  `c82a768532e7fb72d1e8c0353465785fb6fe880cba67a28b62c3f9ee45b9b669`.
  The current patch adds fixed-budget and topology guards; the tested scan,
  selection and native accept kernels are byte-identical.
- Official tokenizer CPU preflight Job `j-1794475888-503043` and its sole replica
  Succeeded. Native `encode_simple_chat(spec="dsv41")` produced 24 independent
  calibration and 17 measured prompts, including chat copies, short EOS/repetition,
  thinking mode, and exact lengths 4095/4096. See `tokenizer-preflight.json`.
- Fixed-budget precedence passed 32 configuration assertions;
  see `fixed-budget-precedence.json`. The latest nine-file patch was also
  validated, applied and checked for idempotence against pristine source;
  see `pristine9-preflight.json`.
- Native worker lifecycle passed the CPU regression in
  [pool_lifecycle_acceptance.py](pool_lifecycle_acceptance.py): the real patched
  constructor defers history allocation, and the actual worker pool hook binds
  the scheduler-owned pool after draft allocation. Disabled Hybrid and ranks
  without draft ownership skip allocation. GPU kernels are not exercised here.
  See [pool-lifecycle-cpu.json](pool-lifecycle-cpu.json).

## Full-model gate

Managed Run `58cc695e-ee65-4046-8df4-2955afa66755`, Job `j-1794476150-416069`,
uses source `7018bd1bc9073be03dc7052bae62ebbc9bd6948f` in an independent clean
shared checkout. It requests one replica with eight H200, 64 CPU and 640 GiB,
TP8/EP8, in `fdj-infra/nex_bp`. Submission was verified at
`2026-11-12T09:35:50Z`. It failed at 17:59 CST because target-only cold startup
exceeded the harness's 1200-second readiness limit. It never entered model
evaluation; `results` was empty. Parent and sole replica reached `Failed`, and
the managed reconciler recorded resource release. This is a startup failure,
not evidence about Hybrid output correctness. See
[full-r1-failure.json](full-r1-failure.json) and
[full-r1-evidence/](full-r1-evidence/) for the immutable configuration, terminal
receipts, log excerpt and complete-log SHA-256.

The second attempt is Run `aa335087-ea2c-4099-aaed-f8da736e4e8b`, Job
`j-1794477911-83691`, source `0fdd86ea741c0f6970bbbfb4a8f2255c30cf4f95`.
It keeps the same eight-GPU allocation and comparison gates, increases each
server readiness limit to 5400 seconds, and uniformly enables fast DeepGEMM
warmup and persistent kernel caches. All runtime outputs are outside its new
immutable source checkout. Target readiness succeeded in 800.42 seconds. The
first calibration warmup then returned HTTP 400 before any measured request;
the original client did not preserve the response body. The pinned native
parser reproduces the cause: `/generate` takes `sampling_seed`, while nsp sent
`seed`. The fix maps the native field while keeping OpenAI `seed`, preserves
bounded HTTP error bodies, and passed the strict protocol fixture and 16 nsp
tests. Parent and every replica of the GPU Job, controller and log relay are
terminal. See [full-r2-failure.json](full-r2-failure.json) and
[full-r2-evidence/](full-r2-evidence/).

The third attempt uses the corrected request contract: Run
`c675617d-beb9-40e1-9ff3-470baea4ea45`, Job `j-1794480511-583250`, immutable
source `8225a6c`, submitted at `2026-11-12T10:48:31Z`. Target and DSPARK completed
all 17 requests: 16 matched exactly, while `reasoning-no-match` diverged at
output index 51 (target token 666 versus DSPARK 42499). Hybrid then failed at
startup because history allocation read a request pool before the scheduler
created it. Parent and all replicas, controller and observer are terminal.
The fix binds history in the native pool hook. The next comparison also fixes
all server random seeds at 42: the third attempt used different server seeds,
despite identical request sampling seeds. Neither change establishes the cause
of the reasoning divergence; all three output equality gates remain required.
See [full-r3-failure.json](full-r3-failure.json) and
[full-r3-reasoning-and-suite-comparison.json](full-r3-reasoning-and-suite-comparison.json).

The next harness includes two serial repeats of the reasoning request and two
one-token continuations of its target prefix in separate `nsp` diagnostic Runs
after each measured window. Prefix replay uses prefill, so it does not establish
the original decode/verify logits or their margin. The diagnostic helper passed
four real HTTP requests through detached `nsp` in
[diagnostics-cpu-preflight.json](diagnostics-cpu-preflight.json); the existing
store, metric and serving tests passed 15/15 in
[nsp-lifecycle-regression.xml](nsp-lifecycle-regression.xml).

The fourth attempt is Run `41a0c650-2df2-4039-8f4a-295e7f93900a`, Job
`j-1794484331-882821`, immutable source
`d834b94fef28086490c7c62e3ee5cfc250fcf45d`. It uses an independent clean source
checkout and output directory, the same TP8/EP8 eight-H200 allocation, and only
reuses the preceding kernel compilation cache. Every server seed is fixed to
42. Target readiness passed in 226.24 seconds; the separate 24-request
calibration trajectory Run and calibrator fitting succeeded. Target and DSPARK
again matched 16/17 requests; the same reasoning token diverged with fixed seeds.
Serial repeats matched target, while one-token prefill continuations chose the
other token in both modes. These probes associate the difference with execution
shape but do not establish the original logit margin. Hybrid became ready, then
failed because STATIC mode omitted its confidence head. The GPU parent and sole
replica failed; controller and observer succeeded, and managed reconciliation
confirmed release at `2026-11-12T12:12:10.853563+00:00`.
Identity and submission receipts are in
[full-r4-submission.json](full-r4-submission.json).

The ten-file bundle now retains the real trained confidence head for STATIC
Hybrid. Native STATIC DSPARK remains unchanged, and missing trained weights
still fail in SGLang's loader. Pristine patch application/idempotence and actual
builder AST checks passed in [confidence-head-patch-acceptance.json](confidence-head-patch-acceptance.json)
and [pool-confidence-lifecycle.json](pool-confidence-lifecycle.json).

The Hybrid-only fifth attempt reuses r4's target/DSPARK correctness receipts
via `--baseline-dir` and `--baseline-source`. Reuse requires exact regenerated
prompts, checkpoint metadata/config/index/tokenizer identity, the frozen r4
source and nine previous patch targets, identical nsp/runtime helpers, and the
original calibrator bytes and provenance. It copies primary output receipts and
diagnostics into the new Run and forbids a cross-allocation throughput claim.
The real r4 CPU fixture passed and rejected changed prompts, checkpoint inventory,
calibrator and source; see [baseline-reuse-cpu.json](baseline-reuse-cpu.json).
The three-mode token equality and long-commit-then-decode gates are unchanged.

That fifth attempt is Run `195ac64f-c389-47e4-99c5-b546632fde5b`, GPU Job
`j-1794486677-162329`, source `2b6a293637efc40d2834a21af6c87580b13f9498`.
The CPU preflight found the trained `mtp.2.confidence_head.proj.weight` in
the official index, and real mounted-model baseline reuse checks passed before
GPU submission. Hybrid readiness took 250.15 seconds. Its measured nsp Run
`ev_f0adef4c025c4596b5c2e256` and all four diagnostic Runs succeeded. Primary
outputs match DSPARK on all seventeen requests. The target-only difference is
the same final reasoning token 666 (`**`) versus 42499 (`**.`), followed by EOS
in both cases. No request or reasoning sample was removed from the gate.

In serial repeats Hybrid continued to choose 42499, while r4 DSPARK's serial
repeats chose 666. All three modes' fixed-prefix prefill probes chose 42499.
These results do not prove whether numerical sensitivity or another execution
shape effect causes the difference; no original decode/verify logit margins
were captured. Strict equivalence therefore remains unresolved. A follow-up
would capture the competing logits at the same token prefix in each execution
shape before choosing a numerical or backend change.

The GPU parent and sole replica ended `Failed` after the strict gate; controller
and observer parents and replicas ended `Succeeded`. Managed reconciliation
recorded resource release at `2026-11-12T12:39:26.046556+00:00`. The source and
335 recovered artifact files remain preserved. Final platform receipts and
the artifact index are named `full-r5-*-final-*.json` and
[full-r5-artifact-index.json](full-r5-artifact-index.json).

In a fresh three-mode run the target-only, DSPARK and Hybrid servers execute
sequentially in the same allocation with the same immutable token IDs and T=0.
The explicit baseline reuse mode instead preserves and verifies earlier
correctness receipts and disables throughput comparison. Every server uses
the pinned runtime bundle; DSPARK leaves Hybrid disabled but retains the shared
native draft window/ring correction. Calibration uses the
separate 24-prompt population. The Hybrid engineering gate fixes fifteen extra
slots per request, records every native verify cycle through an independent CPU
observer, requires a commit beyond the five-token MTP horizon followed by another
decode cycle, and checks output IDs across all variants. Performance results are
interpreted only after correctness passes. No AV throughput, general model
quality, fitted calibration quality or production deployment claim follows from
this small engineering population.

## DeNovoSWE validation at 64K

The real-data pilot uses dataset
`wjn922-01/denovoswe-distill2767-deepseek-v4.1-flash-rollout8-instance720-trajectories4676`
revision `a9c33019adbcd00c93e4fdd47c9dc3e4b851d35f`. Fixed hash order selects
16 different validation instances without looking at model outputs or n-gram
matches. The official V4.1 renderer/tokenizer reproduces complete historical
trajectory token/mask hashes. Every input starts at original token zero and ends
at a supervised assistant continuation: fourteen at 65536 tokens, one at 65494
and one at 65522. There is no synthetic filler. Frozen identities and selection
receipts are in [denovo64k-inputs-r2/inputs.json](denovo64k-inputs-r2/inputs.json).

The managed Run is `b3a6524a-4a2b-47b5-97a7-9db1b306ede4`, source
`f338f2107391f52393474c4605bc009a2ae12d02`, GPU job `j-1794501042-375250`.
Target, DSPARK and Hybrid ran sequentially on the same eight H200 GPUs, with
T=0/seed42, concurrency1, max output512, context69632, token capacity98304,
4096-token prefill chunks and disabled radix caching. The r4 calibrator remains
unchanged. The 16 requests cover seven reasoning prefixes, six post-reasoning
prefixes containing DSML and three other content prefixes; these diagnostic
categories did not influence selection. Both nonexact-64K inputs precede EOS
and completed during prefill in all three modes.

| Mode | Verified-request AL | Verify cycles | All output tokens | HTTP wall seconds | Output tokens/s | p50 seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target | — | — | 5674 | 127.35 | 44.56 | 8.54 |
| DSPARK | 4.1933 | 1335 | 5600 | 101.04 | 55.42 | 6.38 |
| Hybrid | 4.3083 | 1307 | 5633 | 103.33 | 54.51 | 6.53 |

AL includes the initial prefill token of each verified request. Its populations
are 5598/1335 for DSPARK and 5631/1307 for Hybrid, each over fourteen requests;
the two one-token prefill-only responses remain in performance and equality.
Hybrid's mean tokens committed by verify alone is 4.2976 versus 4.1828. Its
81 commits beyond six tokens include 77 followed by another decode, maximum16.
Actual verify contexts are 65537–66047. The AL gain is 2.74%; measured throughput
is 1.64% lower than DSPARK. Full prefill dominates much of this request timing.

Strict token equality failed. Only 5/16 requests match between target and
DSPARK, 5/16 between target and Hybrid, and 6/16 between DSPARK and Hybrid.
All three nsp Runs succeeded; the enclosing engineering gate failed. These
are descriptive timings over different outputs, not an equivalent-output
speedup or SWE task-success result. The source of the differences remains
unresolved. No new GPU diagnosis or retry was launched after observing them.

[analyze_denovo_results.py](analyze_denovo_results.py) independently checks
all frozen prefix hashes and pools native counters against the HTTP receipts.
Its result is [denovo64k-r1-analysis.json](denovo64k-r1-analysis.json). Raw
requests, exact outputs, cycles, comparisons and nsp results are in
`denovo64k-r1-artifacts/run/full-model/`. The gzip receipt archive is
11,767,946 bytes, SHA256
`1ea29a977e4cb945a57f0f99a3dd63664a897d86064f8c056eefa7fdc078d493`;
187 files totaling 54,370,091 bytes were recovered, with archive integrity and
the file index's 186 content hashes verified.

GPU parent/replica ended `Failed` at `2026-11-12T16:55:25Z`; controller and
observer parents/replicas ended `Succeeded`. Managed reconciliation recorded
release at `2026-11-12T16:55:45.653263+00:00`; no active replicas remain.
The exact job identities, transfer jobs and terminal evidence are in
[denovo64k-r1-resource-receipts.json](denovo64k-r1-resource-receipts.json), with
source/toolchain/input pins in
[denovo64k-r1-source-receipts.json](denovo64k-r1-source-receipts.json).
The earlier synthetic 64K Run was cancelled before model evaluation, as recorded
in [ctx64k-r1-cancelled.json](ctx64k-r1-cancelled.json).

## DeNovoSWE context sweep in 8K bins

The sweep completed on 2026-11-13 (Asia/Shanghai), using the same sixteen
validation trajectories as the 64K pilot. It retains 121 original prefixes
across nine 8192-token intervals, with populations 2/9/15/16/16/16/16/16/15;
23 missing trajectory/bin pairs remain excluded. Each prefix has at least
128 recorded assistant tokens remaining and a 512-token generation budget
that stays in its assigned interval. The last interval samples only contexts
near 64K, rather than the whole 64–72K interval.

Managed Run `dd123141-399a-4d23-a83d-b3f2e6d771d5`, source
`0ec794c0a506db753015a5eb2573232c59da463d`, used one eight-H200 allocation
for sequential target, DSPARK and Hybrid servers. All three nsp evaluations
succeeded on all 121 requests. Native verify contexts were independently
pooled in their actual 8K intervals and reconciled with overall HTTP counters.

Overall AL was 4.1517 for DSPARK and 4.2630 for Hybrid (+2.68%). HTTP output
throughput including prefill was 100.42 versus 99.40 tokens/s (-1.02%). The
56–64K interval had +9.96% AL and +1.46% throughput; the sampled 64K interval
had +6.46% AL and +0.79% throughput. The 24–32K interval had -3.27% AL.
These observations do not establish a monotonic context-length benefit.

Strict output equality failed: target/DSPARK matched 11/121 requests,
target/Hybrid 10/121, and DSPARK/Hybrid 14/121. The measurements describe
different generated continuations, so no lossless speedup claim follows.
Hybrid recorded 649 commits over six tokens, 623 followed by continued decode,
with a maximum of sixteen. No samples were replaced or GPU retries launched.

The GPU parent and sole replica ended Failed after the equality gate;
controller and observer ended Succeeded. All 48 transport jobs and three main
jobs are terminal, with zero active GPUs. The 401-file receipt archive and all
400 indexed file hashes were verified. A local log-pagination timeout lost
previously fetched pages; read-only recovery completed the archive, and the
monitor now persists each page before advancing its cursor. Its timeout/retry
regression passed without changing the frozen measurement source.

See the [per-bin report and plot](denovo-ctx8k-r1-report.md),
[machine-readable analysis](denovo-ctx8k-r1-analysis.json),
[pooled-count checks](denovo-ctx8k-r1-pooling-check.json),
[resource receipts](denovo-ctx8k-r1-resource-receipts.json), and
[transport recovery](denovo-ctx8k-r1-transport-recovery-receipt.json).

The [overhead analysis](denovo-ctx8k-r1-overhead.md) reconstructs interior
scheduler intervals from archived logs: medians are 11.30 ms for DSPARK and
13.02 ms for Hybrid. Fixed-width verification still computes sixteen rows
when the acceptance cap is six (86.9% of cycles), and Hybrid disables the
folded accept/commit epilogue while retaining target/draft CUDA Graphs.
These observations identify optimization targets; no profiler attribution
or additional GPU workload was performed. The reproducible calculation is
in [analyze_denovo_overhead.py](analyze_denovo_overhead.py).

## Environment and transport

Image digest:
`registry.gate.yicloud.com.cn/fdj-infra/nexspec-sglang:v41-c6da252c6837-20261104@sha256:03a08910ead2720094402c9bc36fa896611a60e48b6ffb026f0ca6be3a9fd298`.
Official model path:
`/gpfs/shared-model-weight/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`.
Toolchain: clean YiCloud skill commit `f97044f244c6bce3dc45e4dcdf568adf92562d21`.
Credentials remain in the platform-injected files or local external credential file;
no credential contents were transported or included in evidence.

Three immutable toolchain parts were transported by CPU Jobs
`j-1794475002-529064`, `j-1794475002-502553`, `j-1794475002-511439`;
all parents and replicas Succeeded. The initial assemble controller
`j-1794475339-953544` failed before GPU submission because a shallow bundle was
cloned without restoring its shallow boundary. The replacement
`j-1794475741-316771` explicitly unbundled the objects, restored `.git/shallow`,
verified the clean checkout and submitted/reconciled the H200 gate.
Failure receipts are preserved. The full-model controller is
`j-1794476141-919557`; it allocates TP8 only after reading both successful kernel
gates. It keeps the managed reconciler alive until parent and all replicas end.
