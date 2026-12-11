# Synthesis — Stage S5 (adversarial review), thread T10: compression error projected onto answer-discriminating directions

## Summary

This round reviewed six hypotheses. The parent is C-0039, which says the knapsack allocation has more total hidden-state error than `s0le` (the J-search pick) but less error along answer-versus-competitor directions at 5.155 and 5.762 GiB. The other five are its children: C-0057, C-0058, C-0059, C-0060 and C-0062.

The two candidates reached different verdicts:
- **Candidate A** worked only from the bundle and treated E-0011 (the parent projection experiment) as pending. It voted REVISE on the metric use and PROCEED on the test.
- **Candidate B** read E-0011's executor report, which says the registered pattern held at **0 of 2** target budgets, and voted KILL on all six claims.

Both reviewers preferred B for the next step. Both also said no KILL should be recorded yet, for two reasons:
- E-0011's first audit **did not pass**, because its run provenance is incomplete.
- E-0011 measured single answer positions in synthetic prompts, with the span anchored on the gold token. Five of the children are stated on prose, and no post-normalisation prose states exist.

I checked E-0011's `exec_report.md` and `audit_codex.md` directly. They confirm B's primary numbers and the audit failure. Confidence: high that C-0039 lost on E-0011's synthetic panel; low that this result transfers to the prose-scoped children.

---

## 1. Convergent (both candidates)

- **The projected energy is a reweighted squared logit-gap change.** Let e be the arm-minus-FP16 hidden state after the final RMSNorm. Let V have rows w_a − w_j, the output-head differences between the anchor token a and each competitor j. Then the gap changes are exactly δ = Ve. The projected energy is ‖V⁺Ve‖² = δᵀ(VVᵀ)⁺δ, a squared gap change weighted by the inverse Gram matrix of the competitor directions. With one competitor it reduces to δ²/‖w_a − w_j‖². [INFER]
  - A uses the pseudoinverse. B wrote an ordinary inverse, which assumes the competitor directions are independent. E-0011 reports rank 5 for every prompt and order, so the two agree there. [OBS:E-0011/exec_report.md]
- **Projected error is not a working search metric yet.** No audited result shows that it selects a better allocation. [OBS:knowledge/claims.jsonl]
- **Even a true C-0039 could not meet the charter alone.** C-0003 (the benchmark oracle over the five knapsack-independent arms) still trails the knapsack by 1.01 and 0.92 macro points at 5.155 and 5.762 GiB. So any metric from this thread only matters together with a new candidate pool, which thread T07 owns. [OBS:knowledge/claims.jsonl C-0003] [INFER]
- **Closest verified work.** Both candidates place the single-boundary geometry in existing work: DeepFool [FACT:arXiv:1511.04599] (A) and *Greedy Decoding Is Not Precision-Invariant* [FACT:arXiv:2609.26621] (B; a reviewer judged this the closer LLM precedent).

## 2. Divergent points that survived review

### From A
- **A smaller projected energy does not mean a safer decision.** Suppose the gap to one competitor is m > 0, and two perturbations change it by +2m and −2m. Both have the same projected energy, but only the second flips the prediction (new gap −m instead of 3m). A competitor outside the top five can also overtake the leader. This kills any claim that lower projected energy entails better decisions. It does not kill C-0039's ordering prediction itself. [INFER]
- **C-0058 cannot be identified as registered.** Within a fixed six-token set, the span of pairwise differences is the same whichever token is called the leader. So E-0018's same-leader donors cannot separate a leading-token effect from a span effect. A valid test needs same-leader and changed-leader donors on identical recipients, matched for rank, token overlap and span overlap. [INFER]
- **C-0060 has an aggregation problem.** Mean projected energy within a quartile equals E[T·f], where T is total energy and f is the projected fraction. Equal mean fractions can hide different covariance between T and f. The fix is common, reference-defined bins and the energy-weighted fraction ΣTf/ΣT, with the tolerance set in advance. [INFER]
- **C-0062 compares different prefixes.** If each arm trims its own highest-error positions, the two arms are scored on different prefixes. The position ranking used for trimming must be shared by both arms. [INFER]
- **A historical pair cannot validate a selector.** The pair and budgets were chosen after their benchmark ordering was known. A selector claim needs a frozen score, a fresh independent pool, and locked picks compared against both the knapsack and grid. [INFER]
- **Missing nearest prior attempt (raised by a reviewer).** A did not name G-0087 (margin-quartile dm², the squared change in the top-1 minus top-2 logit gap). This is the unweighted baseline A proposes. [OBS:knowledge/graveyard.jsonl]

### From B (subject to the E-0011 audit)

**E-0011 primary results.** Knapsack minus `s0le`, 201 synthetic base prompts × 4 orders, paired bootstrap over base prompts, one fixed configuration per arm and budget. Energies are squared L2 norms of the 4096-dimensional post-norm hidden state. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md]

| Budget (GiB) | Projected difference [95% CI] | Total difference [95% CI] | Verdict, knapsack − s0le (macro) |
|---|---|---|---|
| 4.548 (control) | +8.75 [+6.76, +10.74] | −966 [−1159, −773] | −1.31 |
| **5.155** | −5.29 [−7.49, −3.10] | −869 [−1396, −321] | +0.87 |
| 5.357 (control) | −5.26 [−6.32, −4.28] | −80 [−125, −39] | −0.74 |
| **5.762** | −0.33 [−0.74, +0.09] | −31 [−57, −4] | +1.06 |

- The registered metric was predicted to be 2 and came out **0**. The 32-prompt pilot and each of the three generator seeds also gave 0. All known-answer fixtures passed. [OBS:E-0011/exec_report.md]
- **Audit status: `pass: false`.** The auditor reproduced the primary aggregates from `per_prompt.csv` and spot-checked total energy against raw states. It blocked on two points: missing runtime logs and provenance, and unverified E-0012 inputs to the secondary discordance analysis. [OBS:E-0011/audit_codex.md]

**Per-family split** (point estimates only, no intervals). [OBS:E-0011/results/summary.json]

| Family | Total error, knapsack / s0le | Projected error, knapsack / s0le |
|---|---|---|
| `cls`, 5.155 | 4840 / 2311 | 19.9 / 16.1 |
| `cls`, 5.762 | 702 / 673 | 4.78 / 4.43 |
| `kv`, 5.155 | 2759 / 7129 | 9.6 / 24.3 |
| `kv`, 5.762 | 1218 / 1311 | 3.98 / 4.99 |

- `cls` is in-context classification, and FP16 accuracy there is 0.955. In `cls`, the knapsack's projected error is higher at both targets, which meets C-0039's falsifier ("in-subspace error ranks the knapsack worse at either target").
- `kv` is retrieval, and FP16 accuracy there is only 0.144. The pooled advantage at 5.155 comes mostly from `kv`.
- A reviewer corrected B's pooled argument. "Knapsack has less total error" holds in pooled data, but **not** in `cls`, the family B itself treats as valid. The kill route that survives goes through the `cls` projected error, which is a point estimate with no interval. [INFER]

**Archived prose dm²** (one model per arm, no interval, in-sample for `s0le`). These are the 16 gov_report documents, last 512 tokens. [OBS:/login2-data/leesangjun/SJ/actquant/search/save/spec/Qwen3-8B_H1q.jsonl]
- At 5.155 GiB, knapsack/s0le dm² is 3.758/3.226, a ratio of 1.165, against a TR ratio of 1.062. TR is the total centred-logit squared error.
- At 5.762 GiB it is 1.734/1.506, a ratio of 1.152, against a TR ratio of 1.033.
- The knapsack is worse in every confidence quartile at both budgets.
- A reviewer noted that dm² is a **proxy** for the rank-1 projection, not an exact equivalent. B said the two are proportional, but the per-position divisor ‖w_a − w_j‖² varies with the token pair, so they are not.

**E-0018 is structurally infeasible** (both reviewers accept this).
- E-0011 stores **one** decision position per prompt order: hidden states have shape [201, 4, 4096].
- E-0018, the competitor-substitution test, needs many prose prefixes per document, so that donors can share the document and the FP16 leading token. Those prefixes do not exist in the archive.
- [OBS:E-0011/exec_report.md "Files"] [OBS:experiment/prereg.md]

**Notes for other threads.**
- *Thread T11 (shuffle agreement).* The shared E-0011/E-0012 manifest has FP16 accuracy 0.144 on `kv`, against 0.207 for the knapsack and 0.056 for `s0le` at 5.155 GiB. Shuffle agreement on `kv` may therefore mostly measure agreement on wrong answers. Cheapest check: inspect five FP16 `kv` argmax tokens in `fp16.npz` (0 GPU-h).
- *Thread T09 (compression corrects FP16 reference errors).* The knapsack beating FP16 on `kv` is a new instance for that thread.
- *Discordance join with E-0012.* When lower projected error and higher shuffle agreement favour different arms, the projection-favoured arm is more often correct, e.g. +0.34 [+0.27, +0.41] at 5.155 GiB. Treat this as descriptive and nearly tautological, since projected error is a linearised gold margin. The audit has not verified it.
- [OBS:E-0011/exec_report.md] [INFER]

**Graveyard links for the margin family:** G-0087, G-0001, G-0047 to G-0049, G-0086 and G-0085. [OBS:knowledge/graveyard.jsonl]

**Related work.** Task-based quantization in signal processing designs quantisers to minimise error in a task-relevant linear function of the signal, which is the same structural idea [FACT:arXiv:1807.08305] [FACT:arXiv:2002.04290]. HAWQ and HAWQ-V2 provide the input-side curvature analogue [FACT:arXiv:1905.03696] [FACT:arXiv:1911.03852].

## 3. Conflicts (left unresolved, each with its cheapest resolving action)

| Conflict | A's position | B's position | Cheapest resolving action and cost |
|---|---|---|---|
| **What E-0011 measured, and whether it bears on the prose claims** | Treats E-0011 as the full prose test and makes its audited result the next decision point. | E-0011 is synthetic, single-position and gold-anchored, and measured no prose. Its failure still kills all six claims. | The design question is settled by the executor report: synthetic, gold-anchored, one position per order. Still open is whether **any** archive holds aligned post-norm prose states with FP16 top-6 ids and document ids. A file inspection answers this (0 GPU-h, minutes). If none exists, the prose children are untestable on current data. |
| **C-0039: KILL now or keep** | PROCEED with E-0011; REVISE the metric use. | KILL once the audit confirms. | (1) Restore the missing E-0011 job logs and re-audit (0 GPU-h). (2) Compute paired per-family 95% intervals from `results/per_prompt.csv`, which makes the `cls` falsification formal (CPU minutes). |
| **Children C-0057 to C-0062: KILL or REVISE** | REVISE with specific design fixes (§2). | KILL: their premise ("higher total, lower projected") was never observed. | Neither reviewer accepted a blanket KILL from synthetic data and an unnormalised top-two proxy. The resolving action is the prose-state inventory above. If there are no prose states, the cheapest real test is a new probe that captures post-norm states on non-verdict prose. That needs its own prereg and costs roughly 2–4 GPU-h on L40S [SPEC: estimate scaled from E-0011's 3.69 GPU-h]. |

## 4. Dropped

- **B: "proportional at rank 1"** between the projected energy and dm². Dropped as stated, because the divisor ‖w_a − w_j‖² varies per token pair. It is restated in §2 as "proxy, not equivalent".
- **B: calling C-0059's fixed plausible-token projector a "J variant" and C-0062's trimming a "tail-mean variant" excluded by the charter.** Dropped because these are diagnostic hypotheses, not new search metrics, and a hidden-state projection is not a JSD/KL/CE form. "Hand-tuned constants" in a diagnostic is a design weakness, not a charter violation.
- **B: "high confidence" KILLs for C-0057 to C-0062.** Dropped because the confidence was overstated. The evidence is synthetic, and the prose proxy has one model per arm, no interval and an in-sample bias.
- **B: the attribution for arXiv:2608.26926** ("tracks top-1 minus top-2 gap over the top-5 tokens"). Dropped because a reviewer found that the paper's abstract describes an SQNR-plus-roofline-latency metric instead. The paper exists, but the content attributed to it is unconfirmed. It is left out of the refs.
- **A: "wait for E-0011's prose result".** Dropped because E-0011 has no prose positions, so the wait cannot produce what A expects. A's conditional logic survives.
- **B: "C-0061 is already contradicted".** C-0061 says document sampling leaves energy orderings unresolved. Not adopted: C-0061 concerns prose document bootstrap, and E-0011's intervals are over synthetic prompts. C-0061 was also outside this round's focus.

## 5. Ranked shortlist

1. **Finish the E-0011 audit: restore logs, then compute per-family paired intervals (0 GPU-h).** This decides C-0039 on the panel it was actually tested on.
2. **Inventory prose post-norm states (0 GPU-h).** This decides whether C-0057 to C-0062 are testable at all.
3. **Cancel E-0018 at the next S8.** It is infeasible on E-0011's single-position archive. Its preregistered rows 1 and 2 already send it to "stop" or "preserve status".
4. **Only if C-0039 is ever revived on prose:** apply A's design fixes before any new prereg. These are changed-leader donors for C-0058, the energy-weighted fraction for C-0060, and a shared trim ranking for C-0062.
5. **Hand the `kv` validity flag to T11 (0 GPU-h).**

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0064","kind":"observation","title":"E-0011: no projected-error reversal on synthetic prompts","statement":"In E-0011 (201 synthetic cls/kv base prompts x 4 orders, one answer position each, span of FP16 gold-minus-top-5-competitor unembedding differences on the Qwen3-8B post-RMSNorm state), the knapsack had lower total error than s0le at both 5.155 GiB (-869 [-1396,-321]) and 5.762 GiB (-31 [-57,-4]), and lower orthogonal error at both, so the registered 'lower projected and higher orthogonal' pattern held at 0 of 2 target budgets; in the cls family alone (FP16 accuracy 0.955) the knapsack had higher projected error at both targets by point estimate; the first audit failed on missing run provenance.","status":"observed","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md"},{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/audit_codex.md"}],"parents":["C-0039"],"predictions":[],"falsified_by":"","source":"B"}
{"op":"add","id":"C-0065","kind":"observation","title":"Shared synthetic kv manifest has low FP16 accuracy","statement":"On the synthetic kv retrieval family of the manifest shared by E-0011 and E-0012, Qwen3-8B FP16 answers the gold code word on only 0.144 of prompt orders, versus 0.207 for the knapsack and 0.056 for s0le at 5.155 GiB, so gold-anchored spans and shuffle agreement on that family mostly concern prompts FP16 gets wrong.","status":"observed","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/exec_report.md"}],"parents":["C-0039"],"predictions":[],"falsified_by":"","source":"B"}
{"op":"update","id":"C-0039","status":"hypothesized","notes":"S5 iter 34: E-0011 (synthetic, gold-anchored, one position per prompt) reports the registered pattern at 0 of 2 target budgets and the cls family meets the falsifier by point estimate (see C-0064); not recorded as refuted because the E-0011 audit failed on provenance. Next: restore logs, re-audit, compute per-family paired intervals from per_prompt.csv (0 GPU-h). Lower projected energy does not imply safer decisions (a +2m and a -2m gap change have equal energy), so the quantity cannot be adopted as a metric on this evidence."}
{"op":"update","id":"C-0057","status":"hypothesized","notes":"S5 iter 34: its condition (higher total but lower projected knapsack error on prose) is unmeasured; E-0011 has no prose positions and stores one position per order, so E-0018 cannot form same-document same-leader donors. One candidate voted KILL; both reviewers required the E-0011 audit and a prose-state inventory first."}
{"op":"update","id":"C-0058","status":"hypothesized","notes":"S5 iter 34: not identifiable with same-leader donors, because reassigning the leader within a fixed six-token set leaves the difference span unchanged; a valid test needs same- and changed-leader donors on identical recipients matched for rank, token overlap and span overlap, plus a tolerance fixed in advance. The prose premise is unmeasured."}
{"op":"update","id":"C-0059","status":"hypothesized","notes":"S5 iter 34: its prose premise is unmeasured, and the second prediction is conditional ('if vocabulary-tail dilution explains...') and cannot fail as written; it needs a fixed plausible-token-span baseline and a tail-contribution measurement."}
{"op":"update","id":"C-0060","status":"hypothesized","notes":"S5 iter 34: mean projected energy within a quartile is E[T*f], so equal mean fractions can hide T-f covariance; use common reference-defined bins and the energy-weighted fraction sum(Tf)/sum(T) with the tolerance fixed in advance. The archived prose dm2 (gap error, not total error) is higher for the knapsack in every quartile at both targets; per-quartile total error is not extracted. Overlaps G-0087."}
{"op":"update","id":"C-0062","status":"hypothesized","notes":"S5 iter 34: per-arm position trimming compares different prefixes, so a shared arm-symmetric ranking is required. The premise (excess knapsack total post-norm error) does not hold pooled on synthetic E-0011 but holds in its cls family; it is unmeasured on prose."}
```

```refs-jsonl
{"id":"arXiv:1511.04599","title":"DeepFool: a simple and accurate method to fool deep neural networks"}
{"id":"arXiv:2303.08112","title":"Eliciting Latent Predictions from Transformers with the Tuned Lens"}
{"id":"arXiv:2609.26621","title":"Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference"}
{"id":"arXiv:1807.08305","title":"Hardware-Limited Task-Based Quantization"}
{"id":"arXiv:2002.04290","title":"Task-Based Quantization with Application to MIMO Receivers"}
{"id":"arXiv:1905.03696","title":"HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision"}
{"id":"arXiv:1911.03852","title":"HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks"}
```

```matrix-csv
arXiv:1511.04599,"DeepFool: a simple and accurate method to fool deep neural networks","image classifiers, adversarial perturbation","locally affine decision boundaries","distance to boundary = score gap / norm of boundary normal","method + experiments","nonlinear boundaries; many competing classes","single-competitor case of C-0039's projected energy"
arXiv:2609.26621,"Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference","LLM greedy decoding across numeric precisions","token flips governed by top-k logit margins","perturbation must exceed rank-1 to rank-k gap to flip","empirical study","not about allocation search","closest LLM precedent for margin-direction geometry"
arXiv:1807.08305,"Hardware-Limited Task-Based Quantization","signal processing, quantizer design","linear task function of the signal","minimise distortion of task projection, not of signal","theory + simulation","nonlinear tasks","same structural idea as C-0039 (error matters only through task projection)"
```

---

~~~brief
**What changed.** The parent experiment for the "error along answer directions" idea came back negative on synthetic prompts, but its audit failed and it never looked at prose, so the idea is weakened, not yet dead.
**Question.** Does the knapsack allocation win because it keeps compression error away from the directions that separate the answer from its top competing tokens, even though its total error is larger?
**Result.** E-0011 measured hidden-state error at the answer position of 201 synthetic classification and retrieval prompts (4 orderings each). The predicted pattern, more total error but less answer-direction error than the J-search pick, appeared at 0 of the 2 target budgets (5.155 and 5.762 GiB). The knapsack actually had less total error at both. On classification prompts alone, its answer-direction error was higher, which contradicts the idea.
**Why we think so.** This is from an experiment whose numbers were reproduced by an auditor, but the audit did not pass because job logs are missing. One configuration per method. Older prose measurements (one model per arm, no intervals) also show the knapsack worse along the top answer direction. The five follow-up hypotheses are stated on prose, which was never measured.
**What would prove it wrong.** A completed audit plus per-family intervals showing the knapsack's answer-direction error higher on classification prompts at both targets.
**Disagreements.** One model wants to kill all six hypotheses now. The other wants to keep testing. Both reviewers say: audit first, kill later.
**Next.** Restore E-0011 logs and re-audit, compute per-family intervals, check whether any prose hidden states exist, and cancel E-0018 (competitor substitution, which cannot run on the stored data). Cost: 0 GPU-hours, a few CPU minutes.
~~~