## Review summary

I reviewed the draft's four gaps (C-0129 to C-0132) against the ledger, the graveyard and one independent search. My conclusion is that none of the four should become a research thread as written. C-0129 is the most worthwhile, but it asks about numerical noise, and that is probably too small to reverse allocations that differ by several points. C-0131 and C-0132 each overlap or sit beside an existing thread. C-0130 is a measurement of our own pipeline. The PI-level question the draft misses is whether any admissible configuration beats the knapsack at all.

I did not check each of the draft's cited papers independently. My one independent search, on fake versus real quantization under different terminology, found generic fake-versus-real-kernel gaps (HAWQ-V3, ISQuant). It found nothing on KV-cache or mixed-precision ranking.

## Issues

**I1 (C-0129, major).** The draft names rounding-level precedents: nondeterminism in arXiv:2506.09501 and QServe's 16-bit attention arithmetic in arXiv:2405.04532. Rounding noise is small, and the draft's own pairs differ by several points (E-0022's best draws trail knapsack by 3.67 to 13.83 points). A reversal from arithmetic alone is therefore unlikely, so the Kill outcome is the expected one. The draft also never says what a Win would change inside the search. The cheapest decisive version is a zero-GPU logit-level test. Run both paths on the same 20 to 30 items, measure the maximum logit change ε and the share of decoding steps whose top-two gap is below 2ε. If that share is under about 1%, the question is closed without any scored pilot.

**I2 (C-0131 and C-0130, major).** C-0131 overlaps open claim C-0091 (verify the verdict cache commit boundary), which the ledger already records as role `task`. It also overlaps killed claim C-0124 (transferred query moments beat prompt-tail mask), so the draft's own parents are the supporting tasks. The draft says it holds the mask policy fixed, but `arXiv:2607.11942` already reports ranking changes under query visibility, so the open difference is only "within our allocation space". C-0130 measures the migration of one value inside our own packed cache. It is a supporting task, not a field-level question. Counter-proposal: demote C-0130 to `role: task` under C-0106 and C-0091. Merge C-0131 into the task that traces C-0091, and run it only if that trace shows the verdict path commits the cache before the question.

**I3 (C-0129 and C-0113, major).** The draft's search record never mentions T15's active claim C-0113 (key packing reverses allocation order). C-0113 already asks whether a packing layout reverses a byte-matched 2-bit-key versus 4-bit-key ordering, with a 10-point threshold. C-0129 differs from it only in the arithmetic path. Counter-proposal: fold C-0129 into T15 as the parity check that C-0113's own falsifier requires ("passing parity checks"), and do not open a separate thread.

**I4 (C-0132, minor).** The mechanism is real, but "value 3" is generous. The nearest published work derives the projected per-head value error, so the open step is only whether the combined projection changes complete answers. The draft's 8 to 12 GPU-hour estimate also needs a matched-alignment control, which makes this the most expensive of the four. Rank it last.

**I5 (missing gap, major).** The charter's kill criterion (§8) and the ledger say that no metric-free uniform sample of feasible configurations has ever been verdict-scored (C-0004), and that every selector over the existing pool is capped below the knapsack at 5.155 and 5.762 GiB (C-0003). The draft's E-0030 shows that its sampling law reaches rare layouts at a rate of 0 in 4,096. Whether any admissible configuration beats the knapsack is the one question that decides the charter, and it is absent from the draft. Counter-proposal: a research gap on the achievable ceiling. Verdict-score a stratified sample of about 200 benchmark-free feasible configurations per cap, and report the best-of-n upper bound with its interval. Estimate about 40 GPU-hours, which is below the 64 GPU-hour cap.

I4 and the two minor points above are the only minor issues.

## Ranking

First, the ceiling gap from I5, which changes the direction if it fails. Second, C-0129 reduced to the I1 logit check inside T15. Third, C-0132. Fourth, C-0131 as a task. Fifth, C-0130 as a task. On the focus items, I agree with the draft that C-0074 needs a complete-answer decode of the archived lookup items, and that C-0093 is a zero-GPU review of the locked E-0012 question. Neither is a research gap.

```verdict
pass: false
rank: []
value: {C-0129: 3, C-0130: 1, C-0131: 2, C-0132: 3, ceiling-gap: 5}
retry_ok: []
issues:
  - id: I1
    issue: "C-0129 rests on rounding-level precedents (arXiv:2506.09501, arXiv:2405.04532), and rounding noise is far smaller than the several-point gaps between the draft's own allocation pairs (E-0022: 3.67 to 13.83 points). A reversal from arithmetic alone is unlikely, so the Kill outcome is expected, and the draft never says what a Win would change in the search."
    counter_proposal: "Replace the 3-6 GPU-hour scored pilot with a zero-GPU logit-level check. Run simulated and packed paths on the same 20-30 items, measure the maximum logit change epsilon, and compute the share of decoding steps whose top-two logit gap is below 2*epsilon. If that share is below about 1%, close C-0129. Only a larger share justifies a scored pilot."
    severity: major
    changes: "A small near-tie share ends C-0129 before any GPU scoring; a large share is the only outcome that would justify the scored pilot."
    replaces: "The 3-6 GPU-hour scored pilot on two frozen pairs."
  - id: I2
    issue: "C-0131 overlaps open claim C-0091 (verify the verdict cache commit boundary, role task) and killed claim C-0124 (transferred query moments beat prompt-tail mask). The published audit arXiv:2607.11942 already shows rankings change with query visibility, so only the within-our-space step is open. C-0130 measures value migration inside our own packed cache and is a supporting task."
    counter_proposal: "Demote C-0130 to role task under C-0106 and C-0091. Merge C-0131 into the C-0091 trace and run the reuse comparison only if the trace shows the verdict path commits the cache before the question."
    severity: major
    changes: "Removes two threads and 10-18 GPU-hours of pilots; C-0131 runs only if the C-0091 trace shows a commit before the question."
    replaces: "Separate research threads and pilots for C-0130 and C-0131."
  - id: I3
    issue: "C-0129 duplicates the parity requirement of active claim C-0113 (key packing reverses allocation order, thread T15). The draft's search record never mentions it, so the thread would be opened twice."
    counter_proposal: "Fold C-0129 into T15 as the parity check C-0113's own falsifier already requires, and do not open a separate thread."
    severity: major
    changes: "C-0129 becomes a gate inside T15, not a new thread."
    replaces: "The separate C-0129 thread."
  - id: I4
    issue: "C-0132 is rated value 3, but arXiv:2610.03027 already derives the projected per-head value error. The open step is only whether the combined projection changes complete answers, and the 8-12 GPU-hour pilot needs an alignment control, so it is the most expensive of the four."
    counter_proposal: "Rate it 3, rank it last of the research gaps, and run it only after the cheaper checks in I1 to I3 return."
    severity: minor
  - id: I5
    issue: "The draft omits the question that decides the charter. C-0004 says no metric-free uniform sample of feasible configurations has ever been verdict-scored, and C-0003 says no selector over the existing pool can beat the knapsack. E-0030 reached rare layouts in 0 of 4,096 draws, which does not bound the ceiling."
    counter_proposal: "Add a research gap on the achievable ceiling: verdict-score a stratified benchmark-free sample of about 200 feasible configurations per cap at 5.155 and 5.762 GiB, and report the best-of-n paired interval against the knapsack. Estimate about 40 GPU-hours, below the 64 GPU-hour cap. The outcome is either a pool that can win, which motivates better search, or a ceiling below the knapsack, which triggers the charter's pivot to the search space."
    severity: major
    changes: "Decides whether the charter continues with selection or pivots to the search space (§8)."
    replaces: "Nothing; it is added alongside the reduced C-0129 check."
endorse: []
```

```searches-jsonl
{"query":"fake quantization vs real quantized kernel accuracy discrepancy KV cache mixed-precision configuration ranking","where":"web","purpose":"Independent search for simulated-versus-packed ranking preservation under neighbouring terminology (C-0129).","found":[{"id":"arXiv:2407.11037","title":"ISQuant: apply squant to the real deployment","relevance":"partial","note":"Reports a gap between fake-quantization accuracy and real deployment on different hardware. It does not study KV-cache or mixed-precision ranking."}],"conclusion":"Generic fake-versus-real gaps are documented. No result on allocation-rank preservation for KV-cache or mixed-precision configurations turned up, so the gap's novelty is unresolved but its expected size is small."}
```