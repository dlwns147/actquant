**Use the next six hours to turn E-0184’s causal result into a test of which heads actually benefit from another bit under quad.** Finish the ongoing localization experiments, then test a benchmark-free, two-part width cost that protects both reasoning completion and instruction retention. The decisive comparison is against HX1017+quad at exactly 6,997,856 bytes.

### Why this is the strongest direction

The most important new evidence arrived at 09:33. On 40 stored histories, restoring sustained precision in just three recurrent layers, 11, 12 and 14, reduced nontermination by 37.5 percentage points [20.8, 54.2]. Quantizing those layers in the reverse experiment increased it by 34.4 points [15.6, 53.1]. Restoring layers 19, 20 and 22 gave zero measured rescue despite their greater number of 2-bit heads. These are unusually informative interventions for this project. They establish a causal difference between layer groups under DB7/K3. (`experiments/E-0184/results/exp2/finding_conf.md`, `conf_00/01`.)

The preceding three days explain why this matters.

| Evidence | What it changes |
|---|---|
| Dec 18–20. Small state perturbations change downstream KV codes, and A1's completion selector ties three substantially different allocations at 869/1,024 missing exits. | Local error magnitude and coarse completion scores have limited power to choose widths. `HISTORY.md:374`, `E-0169/report.md:20` |
| Dec 20. C2's optimized allocation loses 17.0 points on MATH despite promising plan ordering. Dec 21. C5q loses 26.5 points against HX1017. | Predicting the order of existing plans is a poor substitute for testing the allocation a cost produces. `E-0179/log.md:20,38`, `E-0183/results/finding.md` |
| Dec 21. At identical deployed bytes, B2T scores 83.5% MATH against 21.0% for its actual unit-sensitivity control. Yet B2T retains the required Zebra object in only 31.5% of finished answers against 97.7% for HX1017. | Layer sensitivity has genuine value. The current sensitivity measurement leaves a second important behavior unprotected. `E-0183/results/finding.md`, seed 162001 |
| Dec 21. Sustained precision changes cause large termination effects in both directions. One-shot effects remain unresolved. | Measure the consequences of continuing to write at a given width through a trajectory. `E-0184/log.md:17–24,31` |

The weak link is **translating a diagnostic into a useful allocation decision**. The team has generated several plausible ideas and executed substantial experiments. Too often the test answers an easier question than the optimizer ultimately asks.

The new result has the same potential trap. Restoring a whole layer to FP32 under nearest rounding establishes neither the benefit of a 2-to-3-bit upgrade under quad nor the cost of paying for that upgrade elsewhere. B2T itself puts every head in layers 11 and 14 at two bits while achieving competitive MATH accuracy. That tension makes a finite-width intervention especially valuable.

### The next six hours

**1. Finish the causal checks already running.** Keep `nb_00..04` and the B2T format experiment. The first independently tests the termination localization on 200 non-benchmark prompts. The second compares sustained restoration at 64 tokens before the reasoning exit and immediately after it. Keep the existing preregistered rules. (`E-0184/results/exp2/prereg_nb.md`, `exp3/prereg_q.md`.)

There is one important interpretation limit. Both format interventions preserve past state error. If neither rescues the answer, add an early branch immediately after prefill and a branch restoring the clean recurrent state at the late point while holding the received history fixed. These distinguish damage accumulated during reasoning from damage that ongoing precision changes can still prevent. A late null alone cannot locate the source.

**2. Make the non-benchmark format test capable of reproducing the failure.** E-0182's 40 synthetic prompts yielded only three observed required-key losses after a successful reasoning exit across all six arms. The forward key margin was already about 20.3 nats. Its apparent 11/12 ordering performance was partly post hoc and mostly tracked termination. (`E-0182/results/finding.md`, Steps 2–3 and scoring.)

Start with a small paired set of fresh, multistep reasoning problems requiring nested objects, randomized field names and an explicit final output instruction. Run B2T and HX1017 under quad. Score missing reasoning exit, missing requested object after exit, malformed JSON and incorrect field contents separately. The existing Zebra parser combines several failure paths in `parsed` (`E-0099/code/tasks99.py:129–142`).

Require the non-benchmark test to reproduce a clear B2T-specific retention deficit before using it to derive a retention cost. If it fails, investigate what distinguishes the benchmark histories rather than assigning a numerical weight to a saturated probe.

**3. Price real width exchanges under the deployed codec.** On non-benchmark traces, estimate the change in reasoning-boundary sensitivity and requested-format sensitivity caused by sustained 2-to-3-bit upgrades and the corresponding downgrades. Use actual quad replay, including the PureWrite queue and downstream projection. Start with the independently nominated layer groups and a control group. Derive the group selection anew from non-benchmark measurements before using it in a cost.

Freeze three equal-byte allocations around B2T:

- A reasoning-only allocation using the measured finite-width benefits.
- A retention-protected allocation that minimizes reasoning harm subject to a retention-loss ceiling set from non-benchmark HX1017 replay.
- A control exchanging the same number and sizes of widths in low-sensitivity heads.

The constrained formulation gives a specific prediction about where B2's reasoning gain can survive. It also avoids fitting a trade-off coefficient to benchmark accuracy. If the two sensitivity measurements select essentially identical exchanges, there is no justification yet for a second cost term.

Test the resulting allocations on the existing development draw of 200 MATH and 150 Zebra items, one seed, full 16,384 cap. Reuse references only after establishing comparable execution. Report paired intervals, cap rates, finished accuracy and retention. Reserve fresh items and two seeds for confirmation. The exact-budget B2T advantage over HX1017 is currently only +3.0 points [−2.0, +7.5], so this pilot can eliminate a bad allocation much more reliably than it can certify a small improvement.

I estimate **3–6 additional GPU-hours** for the initial probes and three-arm development comparison, subject to a timed replay pilot and Slurm availability. E-0182's six-arm truth run took 1.75 GPU-hours, and E-0184's paired full-cap confirmation took about 0.53 GPU-hours. These are planning estimates for related workloads.

### Why prioritize this over the alternatives

Continuing E-0184's error decomposition is worthwhile where it explains the measured width effects. Its current emulator has substantial transfer uncertainty. At 09:17 the nearest emulator produced three times deployed KL on the Q smoke history, independent dither produced 13 times the emulator's KL, and by 09:24 a random restoration mask matched the proposed lost-update mask. The revised experiment may establish useful behavioral effects, but I would avoid making completion of that decomposition a prerequisite for the first real-width test. (`E-0184/log.md:28–30`.)

The strongest external alternative is interaction-aware allocation search. [EvoPress](https://arxiv.org/abs/2410.14649) directly challenges independent layer importance in LLM compression, and [BRECQ](https://arxiv.org/abs/2102.05426) provides a precedent for accounting for dependencies through block reconstruction. Neither establishes transfer to recurrent state quantization. E-0182's combined exchange showed an interaction of −3.0 points [−9.5, +3.5], leaving meaningful interactions possible. If the individual finite-width interventions work but their combined allocation fails, move to block-level search over these measured costs. That result would justify the additional search expense.

R2H remains useful engineering work. Its corrected quality verdict is still provisional in `E-0181/log.md:30–35`. Keep the codec fixed to quad for the cost experiment so that the project can attribute any advance to its own width model, as requested in G-107 and G-108.

The highest-value outcome by the next review is a tested explanation of **which finite width changes preserve both behaviors**, even if the resulting allocation fails. That would tell the team whether to improve the underlying sensitivity measurement, model cross-head interactions, or pursue a different mechanism.

```review
direction: {next: "Finish E-0184 localization, then measure sustained finite-width benefits under quad on non-benchmark traces and test a retention-constrained reasoning cost at 6,997,856 bytes.", why: "Causal layer localization and the exact B2 sensitivity control provide a promising basis for a width model. Transfer from FP32 restoration to affordable width exchanges and preservation of requested output structure remain unresolved.", evidence: "E-0184/results/exp2/finding_conf.md conf_00/01: layers 11,12,14 rescue 37.5 pp and harm 34.4 pp. E-0183/results/finding.md: B2T 83.5 vs B2cT 21.0 MATH, finished Zebra retention 31.5 vs HX1017 97.7. E-0182/results/finding.md: only three post-exit key losses across six arms. E-0179/log.md:20 C2DP -17.0 pp MATH.", test: "First reproduce B2T-specific post-exit format loss on fresh non-benchmark nested-output prompts. Freeze actual quad 2-to-3 and compensating 3-to-2 exchanges from reasoning-only, retention-constrained and low-sensitivity control costs. Compare generated accuracy and retention on 200 MATH plus 150 Zebra development items, one seed, full cap, against matched HX1017 and B2T.", cost: "Estimated 3–6 additional GPU-hours after ongoing localization, contingent on timed replay and cluster availability.", decide: "If retention recovers without a material reasoning loss and the predicted exchanges outperform the control, confirm on fresh items with two seeds. If the non-benchmark deficit is absent, repair the retention probe. If finite-width effects fail individually, revise sensitivity. If they work individually but fail jointly, test interaction-aware block allocation."}
blockers: []
```