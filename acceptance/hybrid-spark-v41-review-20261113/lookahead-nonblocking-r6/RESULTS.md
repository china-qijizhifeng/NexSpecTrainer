# R6 source confidence regression

All 16 real requests completed, emitting 5727 tokens with actual EOS and a 512-token maximum. Contexts span 3659–65536 tokens. Both 32-token warmups also completed.

Every rank exported the same 2,752 records (1,376 proposal/graph pairs). Request keys, hints, cache paths, output counts, native budgets, slot prices and graph choices all match across eight ranks. Seven rounds lowered an original 16-row graph to six rows with a ready short hint. Native AV divergence from R5 did not recur.

Each rank passed 17 module checks, including actual native CPU budgeting with deliberately different local confidence and readiness. The subsequent unsigned shared-memory header extension is separately validated in the following run. This diagnostic is not an old/new throughput comparison; numerical output equivalence remains deferred.

All three platform jobs and their replicas are Succeeded; managed reconciliation completed and all 142 archived files were SHA-verified.
