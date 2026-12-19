# E-0168 p3: correction to B1, then go on with the same call

You were stopped for this correction; your detached jobs on gs15 were left running. Everything in calls/exec_p3.PROMPT.md still holds.

Deviation from the fixed text: it says B1 replays "against the bf16 teacher, using mean teacher-to-plan JS". `code/b1cells.sh teach` dumps another reference: the W4 model with fp32 state and K3 KV (the E-0155 matched teacher). The bf16 teacher is the original unquantized Qwen3.5-4B in bf16 with full-precision KV and state (charter; process/ideas/1219-1822-G_80-S1/codex.md, remedy 1: "P_t the bf16 teacher's next-token distribution"). The original weights are under /SSD/actquant_rloop/models/Qwen; check it is Qwen3.5-4B.

Do:
1. If the teacher job you started (E-0168-p3-b1-teacher) still runs, stop it by its exact PIDs (it is yours) and write its end line (`superseded`). Keep its file if it is complete: it is only a diagnostic, never the search objective.
2. Dump the bf16 teacher on the same prefixes, positions, chunking and batch shape: original weights, no KV quantization (`P68_NOKV=1` or the harness's equivalent), no state quantization. Check it: dumped twice, its distance to itself is at the numerical floor; its distance to the W4 + fp32-state + K3 cell is well above that floor; report both.
3. Run the B1 search with mean JS to this teacher as the only objective; proposals, rounds and tie rules as fixed. Report beside it, without using it, the same plans' distance to the matched reference if that costs < 1 GPU-h.
4. Check every other piece you built once more against the fixed text of A1, the sham and B1 (trace sets, the slope's start at token 2,048, the 0.0423 bound on the trace-level LB95, width 8 when none pass, one DP solve, five sham heads at width 2 with LB95 <= 0 matched on Eq. 8 marginal cost, disjoint prefixes). List each with the file and line in results/probes/p3.md.
5. Names of shared files on gs15: the other call (p2) writes to /SSD/actquant_rloop/E-0168/code too; keep yours under /SSD/actquant_rloop/E-0168/p3 only. /SSD is at 94 %: delete your own captures right after each use.
Then finish the call as its brief says.
