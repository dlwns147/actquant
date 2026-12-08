# Blind review: Stage S1 (diagnose), thread T08, claim C-0040

C-0040 claims that benchmark damage from compression is a hinge: it stays flat until the precision of a few specific modules drops below a threshold, then rises steeply. It also claims the configurations picked by J (the token-averaged JSD to FP16 used in our original search) cross those thresholds.

Both candidates propose sound, benchmark-free experiments that can tell the hypotheses apart, and I found no fatal flaws in either. Candidate A is better for the next step. It explains why C-0040 as written conflicts with the charter and offers a version that can be tested. It adds a free precondition check (P1), and its main experiment (P2) gives predictions under three accounts and records output event types. Candidate B has the stronger control design: it shuffles bits between modules while keeping mean precision fixed. The synthesis should adopt that control. Both candidates miss the most relevant earlier result in the project record (the 12-01 ICL causal controls, described below). A also misstates how many arms are knapsack-independent.

## Missed by both: the earlier ICL causal-control result

`context/PROJECT_recent.md` (12-01 15:51, "READ ICL CAUSAL CONTROLS") records a part-swap experiment on the MLP weights. It found that the knapsack's MLP-placement effect on TREC is **spread across gate, up and down, and adds up**. No single projection carried at least half of it. The effect was about 8–9 TREC points at 5.762 GiB and smaller, and dependent on the rest of the configuration, at 5.155 GiB.

This is direct, audited-log evidence against a "few modules" explanation, at least for MLP weights on ICL. It is the closest earlier test to C-0040, and both candidates should have:
- named it;
- stated what each design adds beyond it (single-module dose-response across bit levels, or a test with mean precision held fixed);
- recorded the predicted outcome given that result.

The same entry and the R3 entry (12-01 16:06) also record an agreed but never-run plan: "8 frozen memory-preserving permutations of OUR MLP bit inventory at 5.762". Candidate B's design is essentially that plan, generalised, and B does not say so.

## Candidate A

**Fatal flaws:** none.

**Evidence problems**
- **Wrong arm count.** A calls the "eight verdict-scored independent arms (s0le, rjsd, sgap, genome, cpf, nvbed, dopt, prbf)" independent. CHARTER §6 and the R14 entry name **five** knapsack-independent arms: s0le, rjsd, sgap, genome, cpf. The R15 entry says nvbed, dopt and prbf were all metric-selected. They may well be knapsack-independent, but A asserts this without checking, and P1 and P3 depend on it.
- **G-0023 revival argued but not demonstrated.** A says the hinge-versus-constant-price distinction "meets G-0023's revive_if" (G-0023 is the additive single-module price, already in the graveyard). That condition requires the different prediction to be "verified against this row's outcome". A only states the different prediction, which is a fair start but not a demonstrated revival.
- **Unsupported "known answer".** Sanity check 2 says a uniform all-module sweep should be "flat from 8 to 4 bits, a steep drop at 2". Nothing in the bundle supports this, and 2-bit uniform configurations may not even be in the admissible search space.

**Fixable weaknesses**
- **Memory confound in P2.** A one-module-at-a-time sweep lowers total memory along with module bits, so a knee could just be a total-precision effect at that operating point. A accepts that memory changes "for a diagnosis", but its "smooth" and "diffuse" columns do not cover this confound. Adding B's mean-preserving permutation as a control fixes it.
- **Reference choice.** Using the grid config as the reference is allowed. But at 2-bit levels, a single-group sweep may leave the region the search actually explores. P1 should limit P2 to bit levels seen in the archive, which A only partly says.
- **Many comparisons.** There are 24 groups × 2 budgets, each looking for the best breakpoint with a ratio of 3 or more. That is a large multiple-comparison surface, and A has no family-wise control. Locking the threshold of 3 is necessary but not sufficient.
- **P3 will be weak.** It reuses the over-used 40-config panel. A correctly limits it to rejection, but with only about 2 eligible pairs at 5.762 it will have very little power.

**Unique value (keep in the synthesis)**
- The two charter conflicts and how A resolves them: the per-module hinge sum is an additive decomposition, which §3 excludes, so A restates it as a knee within one module; and the claim's knapsack half needs the knapsack's allocation, so A drops it, with an open question to the PI.
- P1 as a free gate that can cancel or shrink P2.
- The prediction table with three accounts (hinge, linear, diffuse) and the extra prediction "one dominant output-event type below the knee", which ties to CHARTER §6.
- Synthetic generators with random label names that separate class decisions from name copying.

**Clarity:** good overall. "Layer tercile" and the merging into 24 groups are not specified, and the reader cannot reconstruct the 24 groups.

## Candidate B

**Fatal flaws:** none.

**Evidence problems:** none found.
- The HAQ citation (arXiv:1811.08886, "HAQ: Hardware-Aware Automated Quantization with Mixed Precision") is a real paper with the correct id, and B describes it accurately.
- The layer-16 spike "in both winning and losing configurations" matches the 12-01 15:14 entry.
- The semantic probe being near ceiling at 5.762 GiB matches the 12-01 18:14 entry: accuracy 0.99 at 5.762 versus 0.59 at 5.155.

**Fixable weaknesses**
- **The response probe is at ceiling at one target.** The frozen semantic generator scores 0.988 at 5.762 for s0le. B acknowledges that only logits may move there. In practice the hinge test can only pass at 5.155 on accuracy, but B's success rule requires both budgets. The design should either preregister the logit margin as the primary readout at 5.762 or add a second generator.
- **The mean-bit control is degenerate.** Mean bits are constant within an inventory, and there is one inventory per split. So the "linear model in mean W/K/V bits" predicts a constant on the test split, and the comparison collapses to "hinge versus constant". B should state this. Including several inventories per split would give the mean-bit model real variation.
- **Overfitting and power.** Choosing up to 3 modules and their cutoffs from many candidates using only 16 discovery configurations × 32 episodes risks selection overfitting. The sealed holdout catches this but may leave the result underpowered. B's simulation with planted answers (mean bits only, a planted linear module effect, a planted single-module hinge) partly addresses this and is good practice. It should also report power at realistic noise, not only noiseless recovery.
- **Thin "why the top proposal wins" section.** B gives only one proposal, which is allowed. Its comparison section then argues against alternatives it never proposed.

**Unique value (keep in the synthesis)**
- Bit permutations that preserve mean precision within a fixed inventory. This is the cleanest way to separate "where the bits go" from "how many bits".
- The raw-module-bit control, which separates a true hinge from smooth placement effects.
- The point that two observed bit levels cannot distinguish a hinge from a line.
- Discovery and test inventories that are independently generated and sealed.
- The CPU-only known-answer simulation before any GPU work.

**Clarity:** dense but self-contained. "Bit inventory" and "frozen semantic calibration generator" each deserve a one-line definition.

## Head-to-head

A is more useful as the thread's plan. It fixes C-0040's conflicts with the charter, provides a free gate (P1), and its main experiment gives predictions under three accounts and records output event types. B's mean-preserving permutation design is the better control for the main competing explanation (mean precision), and it costs less. The synthesis should run P2 with B's permutation arm and raw-module-bit control added. Both need to engage with the 12-01 finding that the MLP effect is distributed and additive, and A's count of independent arms needs correcting to five unless all eight are verified as knapsack-independent.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```