Status: I've read the charter, directives, the previous synthesis and the focus claims. Below is my S1 answer.

# Stage S1, iteration 15 (main thread): diagnostic proposals

**Summary.** The six focus claims are competing explanations for C-0011, the open question of why the knapsack beats our search pick s0le at 5.155 and 5.762 GiB. Every one of them is currently supported by reasoning only. I propose three diagnostics, ranked by information gain per GPU-hour:
1. A zero-GPU read of stored outputs that can kill or confirm several hypotheses at once (C-0036, C-0041, C-0045) and settles which task families carry the target gap.
2. A matched-prefix logit probe on an L40S GPU that separates C-0039 (error inside answer-separating directions) from C-0042 (answer stability under shuffling).
3. A crossed synthetic retrieval probe for C-0043 (key collision). It runs only if proposal 1 shows that json_kv matters at the target budgets.

I am fairly confident in this ordering and have low confidence in any single hypothesis. No literature was searched in this session, so no gap here counts as verified novelty, and the papers below are cited by name only.

**Terms.**
- **Knapsack:** the MCKP allocator on FP16-referenced per-layer sensitivities. It is used only as an unchanged comparator, and nothing is derived from its allocation.
- **s0le:** our J-search pick.
- **FP16:** the uncompressed model.
- **Exclusive win:** an item that one arm gets right and the other gets wrong.
- **Target budgets:** 5.155 and 5.762 GiB. **Control budgets:** 4.548 and 5.357 GiB, where the sign of the archived gap is reversed.

Evaluating the knapsack's intact configuration as an arm counts as "diagnostics on existing intact configurations", which is in scope (CHARTER §3). No proposal seeds, mixes or matches anything to the knapsack's allocation.

---

## Proposal 1: zero-GPU stored-output decomposition of the target gap

**Targets:** C-0036 (panel composition), C-0041 (compression corrects FP16 errors), C-0045 (early stop after a correct prefix, parked), and the open question from iteration 14 about json_kv's share at the targets.

**What is measured.** Use the stored `m_helmet200_a100`, `m_lb16k_a100` and `search/save/logit/` outputs for the knapsack, s0le and FP16 (if present) at all four budgets with archived contrasts. For each budget:
- **(a) Per-task share of the gap.** Each task's paired contribution to the knapsack-minus-s0le macro gap, re-weighted two ways: under the historical eight-family weights and under the fresh six-task weights.
- **(b) FP16 status of exclusive wins.** For each arm's exclusive wins, three numbers: the count where FP16 was wrong, the fraction where FP16 was wrong, and those items' score contribution. All three are reported because a larger win set can raise the count while lowering the fraction.
- **(c) Stops after a correct prefix.** Count greedy stops after a correct proper prefix of the gold answer. Report the logit gap at that position (end-of-sequence logit minus the logit of the required next gold token), and compare the count with the paired exact-match deficit.
- **(d) Output type of each loss.** Tag every exclusive loss with an output type: suffix-copy error, valid-but-wrong label, bare "unanswerable", restart, or other.

**Predictions.**

| Hypothesis | (a) per-task share | (b) FP16-wrong among the knapsack's exclusive wins | (c) stops after a correct prefix |
|---|---|---|---|
| C-0036 true | Six-task weighting flips or nulls the target sign | — | — |
| C-0036 false | Sign holds under both weightings | — | — |
| C-0041 true | — | Fraction above s0le's in at least one family besides TREC coarse, at both targets | — |
| C-0041 false | — | Not above s0le's within the paired interval in every non-TREC-coarse family | — |
| C-0045 true | — | — | Count reaches a material share of the deficit at the targets only |
| C-0045 false | — | — | Upper bound below the deficit |
| Retrieval relevant (C-0043/C-0044 live) | json_kv has a non-trivial share at the targets | — | — |
| TREC-only gap (graveyard entry G-0141, the full per-task table: TREC fine +7.9 at 5.155, TREC coarse +9.7 at 5.762) | json_kv share near 0 at the targets | — | — |

Each hypothesis predicts a different readout here, so the experiment discriminates between them.

**Smallest setup.** Stored files only, run as a CPU job through `rloop job --gpus 0`.

**Known-answer sanity check.** Recompute the archived macro contrasts from the per-item files. They must reproduce the CHARTER §4 numbers exactly at all four budgets:
- −1.31 at 4.548 GiB;
- +0.87 at 5.155 GiB;
- −0.74 at 5.357 GiB;
- +1.06 at 5.762 GiB.

Also recompute TREC coarse accuracy: the knapsack must give 0.789 and FP16 0.680. If any value fails, stop and report outcome I (inconclusive). The step (c) detector must flag a hand-made case where the generation is a truncated gold string followed by end-of-sequence.

**Cost:** 0 GPU-h, about 1–2 CPU-hours. One part is unknown: whether FP16 outputs exist beyond TREC, Banking77 and Clinic150. Listing `save/awq_table/*fp16*` settles it, and if they don't exist, step (b) is limited to those families.

**What each outcome changes.**
- **C-0036:** supported or rejected.
- **C-0041:** supported, or rejected outside TREC. If supported, every FP16-referenced metric class has a stated failure mode. That motivates an S2/S3 metric scored against task-defined correctness on synthetic items rather than against FP16.
- **C-0045:** stays parked, or its revival condition for G-0137 (the closed format-failure explanation) is met with evidence.
- **Retrieval:** a json_kv share near zero demotes C-0043 and C-0044 to the control budgets and cancels proposal 3 at the targets.

---

## Proposal 2: matched-prefix logit probe for discriminating-subspace error vs shuffle stability (L40S)

**Targets:** C-0039 (error energy along answer-separating directions) against C-0042 (agreement across answer-preserving shuffles). Total final-hidden-state error serves as the null, standing for the fidelity readings that already failed.

**What is measured.**
- **Arms:** knapsack and s0le at all four budgets, plus FP16. That is 9 forward-pass arms.
- **Prompts:** benchmark-free synthetic ICL and classification prompts generated fresh with a new seed, about 200 prompts.
- **Readouts for C-0039.** Teacher-force a matched prefix and fix a common top-5 competitor set from FP16. Then measure:
  - total error energy ‖Δh‖² at the decision position;
  - in-subspace energy ‖P_U Δh‖², where U is the span of unembedding differences (W_answer − W_competitor);
  - orthogonal energy.
- **Readouts for C-0042.** Greedy answers under 4 shuffles of the demonstrations or documents, scored as agreement rate across the shuffles. Correctness is reported separately.

**Predictions** (the knapsack-minus-s0le sign must match the archived verdict sign: + at the targets, − at the controls):

| Hypothesis | Total-error ordering | In-subspace ordering | Shuffle-agreement ordering |
|---|---|---|---|
| C-0039 true | Knapsack worse or tied | Knapsack better at the targets, worse at the controls | Unconstrained |
| C-0042 true | Unconstrained | Unconstrained | Knapsack higher at the targets, lower at the controls |
| Null (fidelity is all there is) | Knapsack worse at the targets | Same ordering as total error | Same ordering as total error |
| Both false | — | Wrong sign at 2 or more of the 4 budgets | Wrong sign at 2 or more of the 4 budgets, or every arm above 0.98 |

Getting 4/4 signs right by chance happens with probability about 1/16 per readout. That is weak evidence, so this probe can only reject or promote a hypothesis to a prospective test. The 40-config panel is already over-used for adoption. The nearest prior attempts are the margin-crossing and spectral-S entries (C-0039) and R6 crossed-context M and counterfactual-response fidelity (CRF) (C-0042). Those attempts were scored against FP16 outputs. C-0042 is not, and C-0039 restricts error to the decision subspace. Whether that is new enough is unverified until a literature check is done.

**Smallest setup.** One L40S, existing configs, with no_grad. Smoke-test on one prompt first and record time and memory.

**Known-answer sanity checks.**
1. FP16 compared with itself must give Δh = 0 and agreement equal to FP16's own shuffle agreement.
2. Inject random Gaussian noise into the final hidden state. In-subspace energy should then be about rank(U)/d_model of total energy, roughly 4/4096. A large deviation means the projection is wrong.
3. Inject noise only inside U. All of the energy must land in-subspace.

**Cost:** about 4–8 GPU-h for 9 arms, 200 prompts and 4 shuffles. This is estimated by reasoning only. The smoke test replaces the estimate before submission. The cap is 64 GPU-h.

**What each outcome changes.**
- If C-0039 survives, it moves to S2/S3 as a derived search metric: expected decision-subspace error energy on benchmark-free prompts. Its falsifier is a prospective trial on the fresh six-task verdict.
- If C-0042 survives, a reference-free stability metric is proposed in its place.
- If both fail, both go to the graveyard, with revival only for a new decision geometry.

---

## Proposal 3: crossed synthetic retrieval probe for key collision (C-0043), conditional on proposal 1

**Target:** C-0043 (two compressed keys become indistinguishable, so the error follows the physical record). C-0044 (obsolete value) rides along as a second condition at almost no extra cost.

**What is measured.** Synthetic two-key records with a crossed design:
- payloads exchanged between the records;
- shared-prefix payloads that diverge later, which covers the observed suffix-copy failures;
- record positions counterbalanced;
- for C-0044, update order reversed.

For every wrong answer, classify which payload appeared, and compute the paired collision excess (worse arm minus better arm).

**Predictions:**

| Hypothesis | Where wrong answers come from |
|---|---|
| C-0043 (collision) | They follow the physical record across the payload exchange, and the excess is concentrated in the worse arm |
| C-0044 (obsolete value) | They follow the obsolete payload in both update orders, and unchanged keys stay correct |
| Position bias (control) | They follow the position (for example, the last record) regardless of the record |
| Neither | The collision excess has an upper bound near 0 |

The nearest prior attempts are G-0065 (KVR synthetic retrieval, closed) and G-0083 (expected retrieval flips, withdrawn). This probe differs because it predicts which wrong payload appears, not a retrieval score. That difference is what the revival condition of those graveyard entries requires.

**Known-answer sanity check.** FP16 accuracy should be at least 0.95 on the uncompressed records. Planting identical keys must produce a 50/50 split between the two payloads.

**Cost:** about 3–5 GPU-h on an L40S (unmeasured), for the knapsack and s0le at 4 budgets.

**What each outcome changes.** C-0043 and C-0044 are supported or rejected. Because the archive points the target gap at TREC, a positive result would probably explain the 4.548 GiB json_kv trade (+19 for the knapsack). It would not explain C-0011 at the targets.

---

## Not proposed now
- **C-0037 (memory miscounting).** The byte recount is a 0-GPU-h audit with no competing-hypothesis table, so it isn't an experiment in this sense. It should run alongside proposal 1 as a validity gate.
- **C-0038 (uniform-sample prevalence)** belongs to thread T07.
- **C-0040 (module thresholds)** belongs to thread T08.
- **C-0041 (compression corrects FP16 errors)** belongs to thread T09. Its zero-GPU read is included in proposal 1 because it shares the same files; T09 should take the result rather than redo it.

## Why the top proposal beats the others
Proposal 1 costs no GPU time and gives three hypotheses (C-0036, C-0041, C-0045) opposite readouts. It also decides whether proposal 3 is worth running at the target budgets at all. Proposal 2 is the only one aimed at the charter's goal of a derivable search metric, but it spends GPU time and a 4-budget sign test is weak evidence. Proposal 3 most likely explains a non-target budget, so the archive read should gate it.

~~~brief
**What changed.** Iteration 14 left nine competing explanations for why the knapsack (a sensitivity-based baseline allocator) beats our search pick s0le at 5.155 and 5.762 GiB. This iteration proposes three experiments to tell them apart. All of the explanations are still reasoning only.
**Proposals, cheapest first.**
1. **Free re-read of stored outputs (0 GPU-hours).** It answers four questions. Which tasks carry the knapsack's lead at the target budgets? Does the sign survive six-task weighting? Are the knapsack's exclusive wins disproportionately items the uncompressed 16-bit (FP16) model gets wrong? Do greedy generations stop early after a correct partial answer? This can confirm or kill three hypotheses in one pass.
2. **Logit probe on an L40S GPU (about 4–8 GPU-hours, unmeasured).** It runs on fresh synthetic prompts and tests two candidate search-metric ideas. One is that only error along the directions that separate the answer from its competitors matters. The other is that answer stability under shuffled demonstrations predicts benchmark wins. Each idea must match the archived win/loss sign at all four budgets.
3. **Synthetic two-key retrieval probe (about 3–5 GPU-hours).** It tests whether compression makes keys collide. It runs only if step 1 shows json_kv matters at the target budgets. Archived tables suggest the target gains are in TREC classification instead.
**Why this order.** Step 1 is free and decides whether step 3 is relevant. Step 2 is the only one that could lead to a new search metric, which is the charter goal.
**What we don't know yet.** Whether FP16 outputs are stored beyond TREC, Banking77 and Clinic150. Listing the archive folder settles it. Probe run times also replace the reasoning-only estimates once one-item smoke tests have run.
~~~