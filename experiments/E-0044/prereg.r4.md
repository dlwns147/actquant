# E-0044 — Feasibility: copy-divergence events and key-restore ceilings for C-0144

- Id: E-0044
- Type: feasibility (PROCESS.md step 1, PARK -> feasibility check). It counts eligible units and measures attainable precision; it gives no result on C-0144's contrast (b) vs (a), which is not computed.
- Gap: which key subspace carries the copy decision under KV compression — high-frequency RoPE pairs of positional heads (arXiv:2410.06205) or high-energy pairs (arXiv:2606.24033 Block-GTQ; arXiv:2502.01563) — is untested on compressed long-context copy failures (C-0144, scouts/261207-1654-vyme K2).
- Estimand: (1) eligible first-divergence events per allocation and budget; (2) recovery rates at the first divergent step for a full FP16 key-cache restore and a full FP16 q/k-projection-weight restore (descriptive, and the weight-error redirect below); (3) a conservative paired SE bound for C-0144's decisive contrast, from the UNSIGNED disagreement rate d of the two byte-matched targeted restores (positional high-frequency vs highest-energy): SE <= sqrt(d / n_decisive) with n_decisive = 300. Only d is computed and recorded; which of the two arms recovers more is never computed, printed or stored (the decisive test runs on fresh prompts).
- Hypothesis: none tested here. Prereg of C-0144 proceeds only if the feasibility rows below hold.
- Rival mechanism: the record (G-0143 / G-0144: key-cache swap -6.27 vs -6.06, q/k-weight swap -3.25) suggests weight error, not cache error, drives json_kv copy failures; then a key-cache restore cannot decide C-0144 and the registered arms are moot.
- Code change: new
- Inputs: the 40 metric-free band-uniform allocations of E-0022 (`experiments/E-0022/results/cfgs/*.json`, 20 per budget at 5.155 and 5.762 GiB; no knapsack-derived config); Qwen3-8B and the actquant evaluator stack (`/login2-data/leesangjun/SJ/actquant/search`: `evaluator.py`, `model/KIVICache.py`, `model/replace.py`, the json_kv generator used by `tests/rloop/e0013_prep.py`); `config/qwen3.json`.
- Units: one fresh synthetic 16K JSON key-value lookup prompt (UUID values, new generator seed 44044, never a verdict item, prompt hashes checked against E-0022 / E-0029 panels: zero overlap) under one allocation. A divergence event = an output whose parsed value shares a correct prefix of >= 4 characters with the gold value and then differs; scored step = the generated token that contains the first wrong value character (the extracted value is mapped to its generated token span); the replay uses the exact generated prefix before that token, and an event counts only if some gold next token extends that prefix along the correct value (a scoreable copy decision; formatting positions are never scored).
- Units per arm: 1          # the decision rows are aggregates (one unit "all"); event-level rows go to outputs.jsonl
- Arms: 10 allocations (5 per budget, the first 5 E-0022 draws per budget by file order) x 100 prompts = 1,000 generations, every allocation on its OWN 100 distinct fresh prompts (1,000 distinct prompt hashes), so each event has an independent prompt. First count eligible events in EVERY allocation; then select a restore panel of at most 300 events sampled within allocations in proportion to their event counts (at least one per nonempty allocation; seed 44045), and report pooled rates weighted by the observed event counts. On each panel event, teacher-forced re-forwards at the first divergent step: (r0) no restore; (r1) full FP16 key cache; (r2) full FP16 W_q, W_k (keys recomputed with them, other weights compressed); (r3) both; (ta) FP16 restore of the highest-energy key RoPE pairs, all heads; (tb) FP16 restore of the top-25%-frequency RoPE pairs in the positional / previous-token heads (identified once on FP16 by fixed-offset attention on non-verdict text), byte-matched to (ta). For (ta)/(tb) only two blinded per-event indicators are computed: 'exactly one of the two recovers' (disagreement) and 'at least one recovers' (union); which arm recovers is never computed.
- Scorer: recovery per event and arm = from the exact replay prefix, the decoded argmax token agrees with the gold value through every value character it emits and reaches the original wrong-character position; a correct token that ends before that position is continued by greedy replay (same arm) until the position is reached, so the same character decides recovery for every arm; value-extracting parser for divergence detection (E-0035 lesson: whole-reply match is at floor).
- Breakdown: budget (5.155 / 5.762), allocation (10), divergence type (splice to another record's suffix / near-miss / other), layer of largest K error
- Recorded: per event: allocation id, prompt hash, divergent step, gold token and top-5 logits with log-probs at that step for every arm, LM-head top-2 margin, the generated suffix (32 tokens); per prompt: full generated text and token count.
- Sanity test: (r0) re-forward reproduces the generated token at the divergent step in >= 99% of events; an FP16 model (no compression) yields 0 divergence events on 20 prompts.
- Threshold basis: C-0144's decisive test needs ~300 fresh events (eligible rate x prompts makes that attainable when >= 300 here) and a paired SE <= 0.03 (95% half-width <= 0.06 against its 0.15 margin). r1 and r2 are descriptive only: weight_flag = 1 when r2 > 0.5 and r1 < 0.3 marks a possible weight mechanism for the decisive prereg (which then adds a weight arm); it never parks C-0144, since weight and selective cache restores can rescue the same events. Attainability: |recovery(tb) - recovery(ta)| <= d, so C-0144's 0.15 margin needs d >= 0.15; d's 95% upper bound below 0.15 parks the targeted contrast (kill row), proceed (win) needs d's 95% interval inside [0.15, 0.27); every interval (d, union) is a two-stage bootstrap (4,000 resamples): resample the 100 prompts within each allocation (eligibility, hence the event-count weights), then resample restore-panel events within the eligible ones: at d < 0.27 and a true advantage of 0.15, a fresh 300-event panel has paired SE sqrt((d - 0.15^2)/300) < 0.03; anything else is hold. The union indicator bounds positional recovery from above: its 95% upper bound below 0.5 makes C-0144's '(b) >= 0.5' prediction unattainable (kill).
- Review 1 issue 1: accepted — full-key recovery is no longer a gate; the weight redirect needs r2 majority.
- Review 1 issue 2: accepted — the precision gate uses the unsigned disagreement of the actual targeted masks, not a placebo pair; their direction is not computed.
- Review 1 issue 3: accepted — events counted in every allocation first, proportional sampling, count-weighted pooling.
- Revision 1: 2026-12-07, the three review fixes above (before any data).
- Review 2 issue 1: accepted — r1 / r2 only flag a weight mechanism, never park the claim.
- Review 2 issue 2: accepted — d must reach 0.15 to proceed; d's upper bound < 0.15 parks the contrast.
- Review 2 issue 3: accepted — distinct prompts per allocation.
- Revision 2: 2026-12-07, the review 2 fixes (before any data).
- Review 3 issue 1: accepted — scored step is the token of the first wrong value character, eligibility requires a scoreable copy decision.
- Review 3 issue 2: accepted — blinded union indicator; its upper bound < 0.5 kills.
- Review 3 issue 3: accepted — d's interval must lie in [0.15, 0.27).
- Revision 3: 2026-12-07, the review 3 fixes (before any data).
- Review 4 issue 1: accepted — two-stage bootstrap (prompt eligibility, then panel events).
- Review 4 issue 2: accepted — recovery scored at the wrong-character position, shorter correct tokens continued by greedy replay.
- Revision 4: 2026-12-07, the review 4 fixes, exactly as the reviewer wrote them; no new design element, so the PI locks without review 5 (PROCESS.md step 3: re-review only when a fix changes the rival, estimand, verdict rule or action beyond what the review specified).
- Budget: <= 10 L40S GPU-h (1,000 generations at 16K + <= 1,800 re-forwards + head identification; one-item smoke first). Executor <= $10.
- Where: Slurm L40S, QOS normal, jobs aqrl_E-0044-*; Slurm allocates GPUs.
- Actions: win (all win rows hold) -> write C-0144's decisive prereg (arms a, b, b', c, d, e as in the gate notes, units from this count); kill (any kill row) -> C-0144 parked with the measured reason (too few events, or weight error drives the splice: then the question moves to q/k weight bits, a new candidate).

```predictions
- {role: win, metric: eligible_events, group: all, direction: above, threshold: 299}
- {role: win, metric: disagreement_d_lower95, group: all, direction: above, threshold: 0.15}
- {role: win, metric: disagreement_d_upper95, group: all, direction: below, threshold: 0.27}
- {role: win, metric: union_recovery_upper95, group: all, direction: above, threshold: 0.5}
- {role: kill, metric: eligible_events, group: all, direction: below, threshold: 100}
- {role: kill, metric: disagreement_d_upper95, group: all, direction: below, threshold: 0.15}
- {role: kill, metric: union_recovery_upper95, group: all, direction: below, threshold: 0.5}
```
