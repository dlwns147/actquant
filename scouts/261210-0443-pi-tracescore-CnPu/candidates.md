# Candidates (batch 261210-0443-pi-tracescore-CnPu; order random; source hidden)

## K1
- title: Can one cheap pass over the full-precision model's own reasoning traces rank compressed configurations by long-thinking accuracy, where short-answer accuracy ranks them wrongly?
- frontier_row: goal 3 (row 1 MINCE: subset evaluation; row 2 margin model: single decisions; open point: per-task rank agreement and scoring cost for W + KV configurations)
- new_since_rejection: not a margin at one answer position (PI-9), not a stopping score (C-0156, which failed), not completion counts (PI-5). New facts: (1) on the same 300 items, short answers and 16K thinking order the same builds differently (W3: AutoRound .840 / .463, clip .823 / .740, GPTQ .750 / .237; W4-clip .890 / .700 vs W4 .867 / .807); (2) whole-trace teacher-forced dNLL ranked 6-8 state codecs' cap rates (rho .77-.93, development, E-0073) while stop-position scores did not. Nobody here has tested (2) on weight or KV changes.
- root_question: Which cheap signal predicts accuracy in long generation? Running 300 problems at 16K costs 2-3 GPU-h per configuration, too much for a search; the cheap short-answer proxy misorders. If the damage in long reasoning accumulates over many ordinary tokens, the average loss of likelihood on the model's own long traces should carry it, and text of another kind (wikitext) or short answers should not.
- contribution: Win: a per-benchmark score with a mechanism (accumulated drift on the benchmark's own kind of text) at under 1/50 of the cost of the benchmark, which makes a search over W / KV / state on long generation affordable. Loss: no single-pass score tracks long generation across weight, KV and state changes, so a search must pay for rollouts.
- source_type: pi
- thesis: T-1
- hypothesis: across the 14 Qwen3.5-4B configurations with E-0068's 300 thinking-16K results (weights BF16 / W4 x3 / W3 x3, KV 16 / 4 / 3 / 2 / mixed, state FP32 / S8EF / PACE48), Kendall tau between score and thinking accuracy is >= .7 and at least .25 above both short-answer accuracy and wikitext dNLL.
- rival: (a) any dNLL does it (wikitext ties the trace score); (b) bits: total weight + KV bytes ties it; (c) it works inside one component but not across (a weight change and a KV change at equal dNLL give different thinking accuracy).
- estimand: Kendall tau (score) minus tau (best rival) over configurations, with a bootstrap over items and a leave-one-weight-build-out check; per-component taus reported. Prospective part: scores and predicted order of the four arms still running (E-0084 KV3 and mixed; E-0086 two W4 builds) are locked by hash before their thinking results are read.
- poc: 48 BF16 thinking traces on GSM8K TRAIN items (E-0066 / E-0067 stored), teacher-forced under each configuration to 4K tokens; wikitext 8 x 2048; ~3 GPU-h in all; no new benchmark run.
- win_kill: Win: tau >= .7, difference to the best rival >= .25 with lower 95% > 0, and the locked order of the four prospective arms has at most one inversion. Kill: tau < .5, or the difference's upper 95% < .25. It is descriptive of one model and one task; a dense test is the follow-up.
- cost: ~3 GPU-h.
