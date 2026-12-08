Both candidates are read and A's factual claims are checked against the project log. Writing the review now.

# Phase B review: T06 / C-0034 (does lower attention-key cache precision predict retrieval loss?)

## Summary
Both candidates propose the same 0 GPU-h first step: audit how much key-cache bit-width varies among the knapsack-independent configurations that already have verdicts, then relate it to stored json_kv retrieval outcomes. Neither has a fatal flaw. Both have the same weakness: there are only about 5–6 independent configurations per budget, so the real sample size is the number of configurations, not the number of items. Candidate A is more useful. It brings in the prior causal evidence, which I checked against `context/PROJECT_recent.md`, and it adds a cheap causal test (P2). B's single proposal sets up the identification more carefully, but it ignores the existing evidence. I am moderately confident in this ranking.

---

## Candidate A

**Fatal flaws:** none.

**Evidence check.** I verified each tagged observation against the bundle:
- **json_kv part swap at 4.548 GiB.** With the knapsack's K bits put into s0le (the J-search pick), gold-span log-prob was −6.27, against s0le's −6.06 on L40S and −6.10 on A100. This is correct (PROJECT_recent line 49).
- **ICL part swaps.** K recovered 0.06 of the gap at 5.155 and 0.08 at 5.762. This matches the "6–8 %" in A (line 14).
- **q/k score channel.** The q/k weights gave a 2.8 log-prob gain. Correct (line 51).
- **Head-granular K, Nov 30.** Random splits spanned 0.62 / 0.57 macro points. This matches LEDGER line 144.
- **"Four-bit background hid K precision."** This matches LEDGER line 115.
- **C-0010 (Qwen3 recall changes from +4 to −32 between 16K and 32K at one budget).** This matches RESEARCH.md and the claims ledger.

A uses the knapsack swaps only as prior context, not to build anything, which the charter allows for diagnosis. I suspect no fabrication.

**Fixable weaknesses**
1. **P1's inference unit is wrong.** P1 fits a per-item regression with item-clustered bootstrap CIs across about 6 configurations. The slope's uncertainty comes mainly from the small number of configurations, so the item bootstrap will give CIs that are too narrow. A needs configuration-level inference or leave-one-configuration-out sensitivity. B has the second of these.
2. **P1 adds "W bits" as a covariate.** With about 6 points, adding attention-W bits as a covariate is nearly unidentifiable if K and W bits are collinear. A never checks whether the two predictors rank the configurations differently. That check is B's central idea.
3. **The 0.5-bit adequacy threshold is an arbitrary constant.** It should come from a power argument, for example the slope detectable given the across-configuration variance.
4. **P2 compares unlike quantities.** It uses the 2.8 log-prob gain from swapping attention *weights* (q_proj/k_proj) as the scale for a *KV-cache* K-bit effect. These are different perturbations, so the comparison is not a prediction.
5. **P2's sanity check is inconsistent.** It says "FP16 K must reproduce the stored s0le numbers with only the K bits changed". FP16 K changes the configuration, so it cannot reproduce s0le. The real known-answer anchor is the unmodified s0le rerun.
6. **P2 cannot directly test the claim as written.** C-0034 is about configurations *at equal memory*, and P2 changes memory, as A itself admits. A flat dose-response would therefore weaken the claim's premise rather than falsify it, and A should say so.
7. **P3 rests on unconfirmed data and an unsupported cost.** Nothing shows that 32K outputs exist for the independent arms; C-0010 is a picks-minus-knapsack figure. The "≤ 2 GPU-h" cost has no support.

**Unique value**
- A gathers the prior causal evidence that K carries little of either measured gap. This is the strongest prior on C-0034 and should survive into the synthesis.
- A measures the within-budget K spread on the 10,520-configuration archive. This shows whether the search space allows K variation at all, separately from whether the verdict panel happens to contain it.
- P2 is a cheap within-configuration causal dose-response at 16K and 32K. It also covers the claim's length prediction.

**Clarity:** mostly good. Two things need fixing: "LEDGER line 115" is cited as a quote without its context, and "the 12-02 causal localisation" should be restated as "the attention-weight swap that carried the json_kv gap at 4.548 GiB".

---

## Candidate B

**Fatal flaws:** none. B's analysis is valid, but it is incomplete in the ways listed below.

**Evidence problems:** none. B cites only project files, and it makes no numeric claims to check.

**Fixable weaknesses**
1. **B ignores existing evidence.** The 12-01 and 12-02 swaps showed that K carries 0.06–0.08 of the ICL gap and has no effect on json_kv at 4.548 GiB. B never mentions this, so its prior and its framing of the competing hypotheses are under-informed.
2. **B gives one proposal.** The stage asks for up to three, ranked. B defers the length prediction, the second half of C-0034, without designing it.
3. **The leave-one-out comparison is weak.** Comparing held-out prediction error between one-predictor models over about 5 distinct configurations will rarely resolve. B should state the expected chance of an unresolved result before running it.
4. **The setup is restricted to json_kv.** The KILT RAG tasks are not even a secondary readout, which narrows what "retrieval" means for this claim.

**Unique value**
- The identifiability check: count the pairs in which key precision and weight precision rank configurations in opposite directions. If there are no such pairs, the explanations cannot be distinguished. This is the right way to state A's adequacy precondition.
- A synthetic known-answer panel with planted slopes in both directions, plus a self-pairing check that must give zero discordant answers.
- Leave-one-configuration-out sensitivity, and an honest statement that resampling queries gives uncertainty over prompts only, not over new allocations.
- A check that actual memory does not vary systematically with key bits.

**Clarity:** good. It defines json_kv and explains S7/S8 when they first appear.

---

## Head-to-head
A is more useful for the next step. It uses the strongest existing evidence, which is that K carried little in the causal swaps. It also covers both halves of C-0034, the equal-memory slope and the 16K→32K length effect, and it offers a cheap causal probe. B has the more rigorous identification design for the shared 0 GPU-h audit. The synthesis should run A's P1 with B's opposing-ranking count, synthetic known-answer panel and configuration-level inference. It should also fix the inconsistent sanity check and the mismatched comparison scale in A's P2.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```