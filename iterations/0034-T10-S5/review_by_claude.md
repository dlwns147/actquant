# Phase B blind review: thread T10 (projected error along answer-discriminating directions)

## Summary

Both candidates reviewed the six focus claims. C-0039 predicts that, at 5.155 and 5.762 GiB, the knapsack allocation has more total final-hidden-state error than `s0le` (the allocation picked by the J search) but less error in the span of answer-minus-competitor unembedding differences. The other five are children of C-0039.

- **Candidate A** works strictly from the bundle. It treats E-0011 (the parent projection experiment) as pending, which is what `STATE.yaml` says (`status: running`, `analyzed: false`). Its math is correct and careful. Its verdict is "REVISE the metric use, PROCEED with the test."
- **Candidate B** reports E-0011 results and archived per-arm top-two-gap values, and on that basis votes KILL for all six claims. Those numbers come from files outside the bundle, and I could not open them: access to `/login2-data/leesangjun/...` was blocked in this session. B's own description of E-0011's design also conflicts with the bundle's description, and part of B's argument conflicts with B's own per-family table.

I prefer B for the next step, with low-to-moderate confidence. If its numbers hold up, they settle most of the thread at zero GPU cost. But its "high confidence" is overstated, and the E-0011 audit has to come before any KILL is recorded.

---

## Candidate A

### 1. Fatal flaws
None. A's verdicts are explicitly conditional on the audited E-0011 result, so they stay valid whatever that result turns out to be.

### 2. Evidence problems
- **No nearest prior attempt from the project graveyard.** A shows correctly that, with a single competitor, the projected energy reduces to the squared top-two gap change divided by ‖w_a − w_j‖². It then proposes "unweighted squared gap change" as a new baseline. It does not say that this exact quantity (dm², the squared change in the top-1 minus top-2 logit gap) was already tested and buried as G-0087 (margin-quartile dm²), or that margin reweightings make up much of G-0001. The PI directive requires naming the nearest previous attempt for every proposal. This is a real omission, though not fatal, because A already rejects the metric use.
- Citations are correct and used appropriately. DeepFool (arXiv:1511.04599) supports the single-boundary geometry. Tuned Lens (arXiv:2303.08112) is correctly described as a related but different readout.
- One sentence says "The archived top-two squared-gap results available here summarize concordance across configuration pairs. They do not establish the exact knapsack-versus-`s0le` ordering." That is accurate for the bundle: `context/PROJECT_recent.md` gives only concordances.

### 3. Fixable weaknesses
- **E-0018 feasibility is left open.** E-0018 is the competitor-substitution test, which swaps in another prefix's competitor set. A asks to verify that aligned states exist but still says "PROCEED conditionally." It does not ask whether E-0011 stores more than one position per document, and donors from the same document are impossible without that.
- **No combined decision rule.** Several REVISE verdicts are given claim by claim, with no single statement of what should happen if the parent fails, which is the likely case. The last paragraph partly covers this.

### 4. Unique value (should survive into the synthesis)
- **Leader reassignment does not change the span.** Within a fixed six-token set, the span of pairwise differences is the same whichever token is the leader. So the registered same-leader donors cannot identify a leading-token effect (C-0058). This is a correct and important identification point.
- **Symmetric counterexample.** Gap changes of +2m and −2m have the same projected energy, but only the second flips the decision. So lower projected energy does not imply better decisions.
- **C-0060 aggregation problem.** A within-quartile mean is E[T·f], where T is total energy and f is the projected fraction. Use common bins and the energy-weighted fraction ΣTf/ΣT.
- **C-0062 trimming problem.** Each arm trimming its own largest-error positions means the two arms are compared on different prefixes. The ranking used for trimming must be shared between the arms.
- The selector-claim point: a five-arm oracle that is capped below the knapsack means re-ranking that pool can never meet the charter.

### 5. Clarity
Generally good. "Donor" and "advantage" are defined. Two small gaps: "the original gap-score archive" is never named as `save/spec/Qwen3-8B_H1q.jsonl`, and "the locked mixed-outcome reporting rule" is cited without being restated.

---

## Candidate B

### 1. Fatal flaws
None that overturns the bottom line, since no knapsack reversal survives in any valid family. But one argument used for several kills is internally inconsistent; see the second evidence problem.

### 2. Evidence problems
- **The decisive evidence is outside the bundle and unaudited.** These files are cited as OBS:
  - `/home1/.../E-0011/exec_report.md` and `results/summary.json`;
  - per-arm dm² values from `Qwen3-8B_H1q.jsonl`, such as 3.758 / 3.226 at 5.155;
  - the tensor shape [201, 4, 4096] from `e0011_proj_v3.py`.

  None of these appears in the bundle, which records E-0011 as still running. `context/PROJECT_recent.md` gives only concordances for H1q, not per-arm values. I could not check any of these files. I do not suspect invention, because the details are specific and internally coherent. But under the rules they are unaudited executor output, and the KILLs cannot be recorded until S8 audits them. B says this for C-0039 ("KILL after audit") but not for the five children, where it reports "high confidence."
- **The total-error premise is contradicted by B's own family table.** B says "on the only post-norm data, the knapsack has less total error at both targets" and uses this as the main fatal point against C-0057, C-0060 and C-0062. Its per-family table shows something different:
  - In `cls`, the only family where B says the gold token is FP16's actual decision (FP16 accuracy 0.955), the knapsack has higher total error at both targets: 4840 vs 2311 at 5.155 GiB and 702 vs 673 at 5.762 GiB.
  - The lower pooled total comes from `kv`. B itself flags `kv` as possibly malformed, with FP16 accuracy 0.144.

  So the pooled premise failure rests on a family B calls invalid. The kills still go through by a different route: in `cls`, projected error is also higher for the knapsack, so the C-0039 falsifier "in-subspace error ranks the knapsack worse" is met, and so the shared conditional premise fails. But that route is a point estimate with no interval. B's cheapest-check list should make the per-family intervals from `per_prompt.csv` a precondition for every KILL, not only C-0039's.
- **Design mismatch is not resolved.** The bundle (prev synthesis, RESEARCH.md, E-0018 prereg) describes E-0011 as a "full prose projection test" with leading-token competitors taken from FP16. B reports that E-0011 actually used synthetic prompts with gold-anchored spans and "measured no prose positions at all." If B is right, E-0011 never ran C-0039's registered prediction ("matched prefixes with a common top-5 competitor set," on prose). Applying E-0011's decision rows as "the registered counterevidence" is then questionable. The prose-scoped children (C-0057 to C-0062) can only be killed by the prose dm² archive. That archive has one model per arm, no interval, rank 1, and is in-sample for `s0le`, as B itself notes. B should say that the prose evidence for these kills is weak, and that the cleaner reason for retiring the children is that they have no parent effect left to explain.
- **"Proportional at rank 1" is overstated.** Per position, projected energy is dm² divided by ‖w_g − w_c‖². That constant depends on the token pair, so the summed quantities are not proportional across positions. The archived dm² ordering is a good proxy, not an equivalent.
- **Citation content.** arXiv:2608.26926 exists, with the exact title B gives. However, its abstract as returned by search describes a combined metric built from a signal-to-quantization-noise ratio (SQNR) score and a roofline latency model, not tracking of the top-1 minus top-2 gap over the top 5 tokens. B hedged ("per the search summary; I have not read the full text"), but the content it attributes is unconfirmed and may be misattributed. arXiv:2609.26621 exists, and its abstract does stress the top-two logit margin at the lm_head, which fits B's use. The task-based quantization papers (arXiv:1807.08305, arXiv:2002.04290) and the HAWQ papers (arXiv:1905.03696, arXiv:1911.03852) fit their stated roles.

### 3. Fixable weaknesses
- **Over-applied charter exclusions.** B calls C-0059's fixed plausible-token projector a "J variant" and C-0062's trimming a "tail-mean variant" that the charter excludes. Those exclusions cover new search metrics. C-0059 and C-0062 are diagnostic hypotheses, and a hidden-state projection is not a JSD/KL/CE form. The same goes for "hand-tuned constants: FATAL": diagnostic cut-offs are a design weakness, not a charter violation. The kills do not need these arguments.
- **One sentence leans the wrong way.** "Projected error matches the verdict sign at 4.548 … total error misses both 4.548 and 5.357." B correctly calls this a one-budget difference from one model per arm, but the sentence should not appear in a KILL section without that caveat right next to it.

### 4. Unique value (should survive into the synthesis)
- **E-0011 numbers and per-family split**, pending audit. Pooled, projected error at 5.155 is −5.29 [−7.49, −3.10] and total error is −869 [−1396, −321], knapsack minus `s0le`. In `cls`, the knapsack is higher on both measures.
- **E-0018 is structurally infeasible.** If E-0011 stored one decision position per prompt order, same-document donors with the same leading token barely exist. That is a direct reason to cancel E-0018, and A misses it.
- **Archive dm² per quartile.** The knapsack is worse in every quartile at both targets, and its relative excess (about 16% and 15%) is larger than its TR excess (about 6% and 3%). TR is the total centred-logit squared error.
- **Graveyard links** for the margin family: G-0087, G-0001, G-0047 to G-0049, G-0086, G-0085.
- **Notes for other threads.** E-0012's `kv` manifest may be malformed: FP16 accuracy 0.144, cheapest check is to inspect five FP16 argmax tokens. And the knapsack beats FP16 on `kv` (0.207 vs 0.144), which is a new case for T09.

### 5. Clarity
Good structure, IDs explained, units given. "Decision row 1/2" of the E-0011 and E-0018 preregs is quoted only in part. The arm mapping "`finals#(2b+1)`" needs a one-line explanation of what `finals` indexes.

---

## Head-to-head

B is more useful for the next step. It brings E-0011 and archive evidence that, if the audit confirms it, removes the parent effect and every child's explanandum. It also shows that E-0018 cannot be run as registered. A is the more careful analysis on the bundle as it stands, and its identification points (span invariance under leader reassignment, the E[T·f] aggregation, the shared trim ranking) should survive. Neither candidate is ready to record KILLs. The first action is the zero-GPU-hour S8 audit of E-0011, with per-family paired intervals and a check of what E-0011 actually measured: prose or synthetic, FP16 leader or gold.

```verdict
preferred: B
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: ["arXiv:2608.26926 content attribution (paper exists, but its abstract describes an SQNR plus roofline-latency metric, not top-1/top-2 gap tracking over top-5 tokens)"]
```

Sources: [arXiv:2608.26926](https://arxiv.org/pdf/2608.26926) · [Emergent Mind summary of 2608.26926](https://www.emergentmind.com/papers/2608.26926) · [arXiv:2609.26621](https://arxiv.org/pdf/2609.26621)