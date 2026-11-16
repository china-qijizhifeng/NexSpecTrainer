# R4 bounded diagnostic

Both 32-token warmups and both diagnostic requests completed. The diagnostic requests emitted 118 and 109 tokens, ending at real EOS after 22 and 19 verify cycles. Their approximately 0.71 s and 0.51 s HTTP durations are plausible, but are not a throughput comparison.

The source observer recorded 43 steps: 35 six-row unready, four sixteen-row unready, two cold, one long and one six-row short. Rank decision files were absent: scheduler termination did not invoke the atexit hook. Cross-rank agreement is therefore unproven and the earlier uninstrumented stall remains unresolved.

All three jobs and their replicas are terminal; managed GPU reconciliation completed. See resource-receipts.json.
