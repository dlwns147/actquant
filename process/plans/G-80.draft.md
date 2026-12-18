The theory route has ended four times without a design, and no published allocator other than GGA has been run on
our codec and final score. So the next step is the missing comparison, and theory restarts from what it shows.

```plan
goal: "G-80"
question: "At equal packed bytes, does any published state allocation rule other than GGA Eq. 8 (STEPQuant lifetime x row impact; PACE retained error) give more correct answers on Qwen3.5-4B than the DP over clean 2K Eq. 8?"
theory: "STEPQuant weights the error by how long it lives, PACE by decay only, Eq. 8 by the loss gradient at the full-precision reference. Four derivations (lup1, fpt1, ops1, tbr1) gave known results or no design. Missing: which of these accounts orders accuracy, since only Eq. 8 has been scored on it."
method: "none"
baseline: "DP over clean 2K Eq. 8 at 6,998,368 B: 46.67 % MATH dev (experiments/E-0138/report.md). PACE and STEPQuant allocators at this budget: not run yet: S1 runs them"
measures: "S1 and S3 score capped accuracy of free generation to 16,384 tokens, paired by item and seed, at equal packed bytes. The cost itself never sees accuracy. confirmed: accuracy is the verdict only (G-89)"
prediction: "STEPQuant and PACE rules rank below Eq. 8: the GGA paper reports 69.83 vs 63.67 with the same write window, and decay did not correlate with sensitivity across layers (arXiv:2611.38968). A reversal would say the loss gradient is the wrong weight at 2-3 bits"
steps:
- {id: S1, kind: "first_test", does: "Build the STEPQuant and PACE allocations as their papers state them, on the PW-S8 codec and menu {2,3,4,6,8}, by the same per-head DP at 6,998,368 B and 9.09 MB. Where a paper's own codec fits the byte budget, add that native arm. Score against the Eq. 8 DP and the GGA+PW rule on 120 MATH dev items x 8 seeds and on ZebraLogic, W4 + K3, cap 16,384. Report cap rate, length bins, width tables and packed bytes. Plans whose widths agree with Eq. 8 on at least 95 % of heads are not decoded.", advances: "test", branches: ["A published rule beats the Eq. 8 DP with a paired 95 % lower bound above 0 (about +3.2 points at 8 seeds; the stored plans reach +9.1 at this size, scouts/261219-0458-IP4E/pi_facts.md) -> S2", "No published rule beats it at either size; Eq. 8 DP stays the bar -> S3"], cost: "<=32 GPU-h / 2 calls"}
- {id: S2, kind: "probe", does: "On the winner and Eq. 8, swap the widths of one layer band at a time at equal bytes and score accuracy, to find which heads carry the difference and whether lifetime or row impact chose them.", advances: "theory", branches: ["One factor carries at least half of the difference: it is the missing term and the new bar -> replan", "No band carries it: the difference is spread; the winner is the new bar -> replan"], cost: "<=16 GPU-h / 1 call"}
- {id: S3, kind: "first_test", does: "Take the nearest distinct design whose two value gates both call it valuable and run its smallest contest on the same items against the Eq. 8 DP and a same-count control ranked by live readout error. Its cheap stop check (does it choose other widths?) comes first.", advances: "test", branches: ["It beats both with a paired 95 % lower bound above 0: it becomes our method, its derivation and other sizes follow -> replan", "It ties, loses or picks the same widths -> replan", "No candidate passed both gates -> replan"], cost: "<=24 GPU-h / 2 calls"}
caps: {scouts: 0, derivations: 0}
running: "The two value gates of scouts/261219-0458-IP4E finish; the derivation step of plan 1219-0445-G_80 does not start"
failed_before: ["Four derivations without a design (knowledge/derivations.jsonl)", "Whole-plan replay and live readout error did not order plans better than Eq. 8 (experiments/E-0155, E-0154)", "Horizon-weighted and 16K Eq. 8 lost 8.75 and 18.75 points (experiments/E-0138/report.md)"]
against: ["The published order already favours GGA, so S1 may only confirm the bar", "PACE's published rates are 5.03-6.44 bits per value, above 4.45, so its rule on our codec is an adaptation (process/frontier.md)"]
alternative: "Derive the surviving candidate first. Not now: the last four derivations changed no choice, and a win over Eq. 8 alone would leave two named rivals open."
answer: "none"
```
