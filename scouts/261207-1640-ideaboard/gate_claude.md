All five candidates are retired: none passes. **K7** is answered by the internal record and the other four are REJECTs.

### K7 — prune depth follows key bits because pruning removes rotated quantization noise (C-0123)
- **Nearest internal result.** E-0036 was preregistered on C-0123 and passed its audit. Its outcome was "hold". It tested this exact mechanism by running the joint bit-and-depth choice with the final mask on and off. The joint gain over the simple policy was 0.5452 with the mask on and 0.5384 with it off. The kill row needed the mask-off gain below 0.05, so the claimed mechanism did not show up: the gain is the same with or without the mask. C-0130 adds that under the same cap no layer ever chooses 2-bit keys (13 layers choose k3p16, 23 choose k4p32). The 2-bit setting the hypothesis depends on is never selected. The graveyard note at iteration 115 already said to close this pruning-coupling thread if E-0036 also missed.
- **Nearest paper.** ThinK (arXiv:2407.21018) and LeanK (arXiv:2508.02215). In the matrix both are recorded as stacking with KIVI, with "no quantization-noise model" and "no interaction model".
- **Strongest case against it.**
  - The claimed effect is a property of the fake-quant simulator, not of deployment. A packed ThinK cache stores only the kept channels, so there is no noise on pruned channels for a "second mask" to remove (compare C-0137, simulated vs packed parity).
  - If the query is pruned on the same channels, the final mask does nothing by construction, which is what the on ≈ off result shows.
  - The 0.54 joint gain is real, but it is not this mechanism. It belongs to T-3 / C-0125 as a separate coupling question.
- **If it wins / loses.** If it won, the advice would be to tie prune depth to key bit width in one simulator. If it loses, nothing changes. Pattern: `peripheral`, and already answered.

### K10 — 2-bit-weight allocations floor UUID retrieval at 5.155 GiB (C-0103)
- **Nearest internal result.** C-0127 (from the E-0027 pilot, which failed its audit) already has the 2-bit K/V cache-lean arm at 0.0 in all three conditions. FP16 itself scored only 0.31–0.37 because its verbose answers defeat the parser. C-0102 already explains the floor: an all-3-bit base does not fit under 5.155 GiB. The parent C-0098 (redundancy and ranking) is parked.
- **Strongest case against it.** This is a feasibility check on one benchmark scorer. Every outcome leads to no metric and no method. Charter §2b names exactly this case (T14 / E-0027) as weak: a verdict diagnostic with no decision downstream. Pattern: `measurement-only`, `remeasure`.
- **Contribution.** I cannot write one: "a 30-item pilot is at floor" is not a finding.

### K11 — near-miss copy errors: right record chosen, value copied wrong (C-0055)
- **Nearest internal results.**
  - C-0106 (E-0022): 70.3% of 1,602 failed outputs share the gold value's first 8 characters, and only 5.8% equal another record's value.
  - C-0118 (E-0029): 9% are splices of the target record's start with another record's ending.
  - Charter §6 already lists "json_kv suffix copy errors".
  - So the second (archive-based) prediction is already answered.
- **Nearest paper.** Induction heads (arXiv:2209.11895), recorded in the matrix as "Compression and exact suffix provenance remain untested".
- **Strongest case against it.**
  - What remains is the payload-exchange test and the conditional suffix-logit test. That is a finer description of an observed failure, and the candidate names no metric or search method that would change if it came out true.
  - The "worse configuration" is a random draw against a knapsack with 1 failure in 100. The size of the excess is not in question.
- **Verdict reasoning.** The untested terms mean it is not a clean MERGE. It becomes a value question only if someone derives a copy-fidelity search metric from it and tests that metric against the knapsack. Pattern: `measurement-only`.

### K17 — compression improves question ordering on TREC coarse vs FP16 (C-0025)
- **Nearest internal records.** C-0024, C-0026 and C-0020 are sibling accounts of the same TREC coarse gain. E-0008 was abandoned. E-0002 failed its audit; its unaudited raw outputs point against a constant class offset, but the numbers are not citable.
- **Nearest paper.** Batch Calibration (arXiv:2309.17249): bias that is a constant per-class offset can be removed; bias that is not, cannot.
- **Strongest case against it.**
  - This is a single-task slice of account (c), "compression corrects FP16 errors" (C-0041, parked).
  - It is a "why" analysis built on the knapsack's own configuration, which the charter puts close to out of scope.
  - It is a verdict diagnostic with no metric downstream (§2b).
  - Even a positive AUROC result leaves the search procedure unchanged.
- Pattern: `split`, `measurement-only`.

### K18 — power of the joint verdict (C-0023)
- **Nearest internal results.**
  - E-0004: question-level dependence inflates paired variance by at most about 8% (ratio 1.08 / 0.99).
  - C-0095 (E-0024, audit pass): sizes the locked comparison at 423 / 221 question clusters per task for a 2-point lead.
  - So the dependence half is settled, and the sizing half is already derived for the six-task design.
- **Strongest case against it.** It computes trial-design power; it is not a research question. Whatever it returns, the action is the same: size the §7 trial accordingly. The only new term, the false-loss probability at non-target budgets, is a calculation to fold into the next trial's preregistration. Pattern: `cannot-fail`, `measurement-only`.

As the batch suggested, the remaining value is in T-1 and T-2, not in these follow-ups. The one thread worth keeping is the 0.54 joint bit-and-depth gain from E-0036, which does not depend on the final mask. It belongs to T-3 / C-0125 as a new coupling question, and only if a mechanism for it is stated.

```gate
gate:
- {id: "K7", verdict: REJECT, class: incremental, pattern: "peripheral", parent: "C-0116 (T-3)", nearest: "E-0036 (audit pass, hold: joint gain mask-on 0.5452 vs mask-off 0.5384); C-0130; C-0125; ThinK arXiv:2407.21018; LeanK arXiv:2508.02215", reason: "The registered mechanism test already ran: the joint bit-and-depth gain is unchanged with the final mask off, so 'the second mask deletes rotated noise' is not supported; no layer chooses 2-bit keys under the cap (C-0130); the effect only exists in the fake-quant simulator, since a packed ThinK cache stores no pruned channels and a pruned query makes the mask a no-op.", contribution: "None that survives E-0036; the mask-independent 0.54 joint gain is a separate T-3 question needing its own mechanism."}
- {id: "K10", verdict: REJECT, class: superficial, pattern: "measurement-only", parent: "C-0098 (parked)", nearest: "C-0127 (E-0027 pilot: cache-lean 0.0, fp16 0.31-0.37 parser-limited); C-0102", reason: "A floor/ceiling feasibility check on one scorer that is already partly observed and fully explained by C-0102; no metric or method depends on the outcome (charter 2b: T14/E-0027).", contribution: "None: 'a 30-item UUID pilot is at floor at 5.155 GiB' is not a finding."}
- {id: "K11", verdict: REJECT, class: incremental, pattern: "measurement-only", parent: "C-0110 / C-0106", nearest: "C-0106 (70.3% near-miss, 5.8% other-record); C-0118 (9% splices, E-0029); Induction heads arXiv:2209.11895", reason: "The archive prediction is already answered by C-0106/C-0118; the remaining payload-exchange and conditional-logit tests describe a known failure (charter 6) and name no search metric or method that would change; it becomes a value question only if a copy-fidelity search metric is derived from it and tested against the knapsack.", contribution: "Compressed Qwen3 lookup failures are suffix-copy errors after correct record selection: a refinement of C-0106 with no downstream decision."}
- {id: "K17", verdict: REJECT, class: incremental, pattern: "split", parent: "C-0020 (open; E-0008 abandoned, E-0002 failed audit)", nearest: "C-0024/C-0026 siblings; Batch Calibration arXiv:2309.17249", reason: "A single-task slice of account (c) (C-0041 parked), and a 'why' analysis built on the knapsack's own configuration; even a positive AUROC change leaves the search procedure unchanged (charter 2b).", contribution: "The knapsack improves class ordering on TREC coarse over FP16: one-task trivia for a compression-search reviewer."}
- {id: "K18", verdict: REJECT, class: superficial, pattern: "cannot-fail", parent: "C-0094 / C-0014", nearest: "C-0095 (E-0024: 423/221 clusters per task); E-0004 (dependence at most ~8%)", reason: "Trial-design power arithmetic, not a research question: every outcome leads to the same action (size the 7 trial); dependence is already settled by E-0004 and sizing by C-0095; the false-loss term belongs in the next trial's preregistration.", contribution: "None beyond a sample-size table."}
```
