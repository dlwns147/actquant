# Phase B: blind review of candidates A and B (S1, iteration 2)

**What I checked.** I read CHARTER, directives, STATE, claims, graveyard, `prev/`, and the R17 and R18 reviews in `context/codex_rounds/` and `context/PROJECT_recent.md`. I also looked up the less common citations.

**How the two compare.** Both candidates propose the same three studies in the same order: C-0014 (fresh-item inventory and joint power), then C-0020 (TREC class offset vs. ordering), then C-0021 (blinded RAG adjudication). Their quality differs mainly on C-0020.

---

## Candidate A

### 1. Fatal flaws
None that invalidate the main conclusion. P1 (the C-0014 audit) is sound and ranked correctly. P2 has a serious design weakness, listed under 3a.

### 2. Evidence problems
- **No fabrication found.** arXiv:2411.00640, 2102.09690 and 2109.05289 are real and are cited for claims they support.
- **OBS tags check out.** I checked the SE 0.38/0.35 vs. the pooled 0.183, the 22 vs. 15 split with p = .324, and lower first-gold log-prob on all four RAG tasks. All match `prev/synthesis.md` and `R18_review_by_codex.md`.

### 3. Fixable weaknesses

**a. P2's "pure offset" outcome can never be reached.**
- [INFER] Row 1 predicts a log-odds shift that is "constant to numerical precision". Two different quantized networks never produce exactly constant per-question shifts, so this row cannot occur. The experiment can only reject offsets.
- Row 3 then concedes that a near-zero ordering change "cannot establish constant offsets". So no outcome supports the offset account.
- The useful question is how much of the gain offsets remove. That needs an effect-size split, such as B's offset-corrected gap ratio R, plus an equivalence bound on the change in AUC.

**b. P2 will probably stop before measuring anything, and has no fallback.**
- [OBS:context/codex_rounds/R17_review_by_codex.md:30] The reviewed R17 minimum scored only "the same original losing answer and its mapped counterpart". In other words, it stored two-label odds on discordant prompts, not all six terminated label scores.
- A's own stop rule ("record the missing scores and stop") is therefore the most likely result. A gives no costed GPU fallback.
- So a 0 GPU-h, 0-information outcome is the expected case, and P2's ranking above P3 isn't earned.

**c. P1's decision rule is vague.**
- "An identifiable range" and "power crosses 80% within the observed variance range" are not thresholds fixed in advance.
- The table's three rows overlap, for example a variance-limited case where every task has coverage. An outcome could be read into any row after the fact.

**d. P3 relies on human readers without saying who.**
- "Two readers" plus human adjudication is the most valid design. But CHARTER §1 says the PI intervenes rarely, and A doesn't name who reads or estimate the hours.

### 4. Unique value worth keeping
- **P1 known-answer checks:**
  - an exposed item re-inserted under a different split ID must count as 0 fresh items (this tests deduplication across HELMET and LongBench-E splits);
  - comparing an arm with itself must give 0 on every resample;
  - a prompt-hash or scoring-convention mismatch disqualifies a historical contrast as a variance estimate.
- **P3 fixtures:** a sentence that explicitly *rejects* the gold entity must get no credit even when the substring scorer matches it. Swapping arm labels must exactly reverse the sign.
- **P3 wording is appropriately narrow.** An adjudicated advantage alongside lower first-gold probability "leaves the odds of unscored alternative answers unknown". It does not claim the endpoint is invalid.

---

## Candidate B

### 1. Fatal flaws
None that invalidate the main conclusions. One mathematical error affects a secondary P2 metric and its known-answer check (3a).

### 2. Evidence problems
**Citations: no fabrication found.**
- I confirmed arXiv:2405.02743 (Reif & Schwartz, NAACL 2024) and arXiv:2305.19148 (Fei et al., ACL 2023) by search.
- arXiv:2102.09690, 2309.17249, 2109.05289, 2305.06984, 2411.00640, 2407.09141 and 2308.14508 are standard, correctly titled papers.

**Wrong source for one OBS tag.**
- B attributes "175 / 152 unique hashes" to `R17_review_by_codex.md`.
- That number comes from Codex RAW1 (`context/PROJECT_recent.md` 12-01 15:14; `context/LEDGER.md:192`).
- The fact is correct; only the attribution is wrong.

**Possibly misread share.**
- B's H-offset consequence says the TREC *coarse* lead is "about 59–70 % of the HELMET deficit". The source says "TREC coarse / fine explain ~59 % / 70 %".
- That reads as coarse ≈ 59% and fine ≈ 70%, not a range for coarse alone. B's figure is untagged and should be re-derived per budget before it enters the ledger.

**Literature-gap claim is slightly overstated.**
- "No study of how quantization changes ICL label bias" holds for label bias *versus discrimination*.
- But B misses the closest neighbour: *When Quantization Affects Confidence of Large Language Models?* (arXiv:2405.00632). It reports that 4-bit GPTQ lowers confidence in true labels, mostly on items where full precision was already unsure.
- That paper is about confidence and calibration, not per-class offsets vs. ordering, so the gap survives. It should still be named.

### 3. Fixable weaknesses

**a. The claim that Hand–Till M is "exactly invariant" to per-class offsets is false as defined.**
- Hand–Till's Â(i|j) ranks items by p̂(i|x). With six classes, adding a constant to class *b*'s logit changes each item's softmax denominator by a different amount, so the ranking by p̂(a|x) can change.
- Counterexample: logits x₁ = (0, 0, 0) and x₂ = (0, −5, 5) give p(a) of 0.333 and 0.0066. After adding +10 to class *b*, they give ≈ 4.5e-5 and 0.0034. The order flips.
- Consequence: B's known-answer check ("+1 nat to one class, M equal to machine precision") will fail for every class except the shifted one.
- Pairwise AUROC on B's own s_ab (log P(a) − log P(b)) *is* invariant.
- **Fix:** define M on pairwise conditional log-odds. The primary metric R is unaffected.

**b. The H-null reading of P-main doesn't follow.**
- P-main uses TREC *train-split* questions with different demonstration sets. If the gap fails to replicate there, that does not show a winner's curse on the 175 verdict items. It could be specific to the prompts or demonstrations.
- C-0008 should be weakened only if P-verdict also fails to replicate.

**c. Fitting accuracy-optimal per-class offsets is non-smooth and noisy.**
- With six classes and about 100 questions per fold, R's interval may be wide.
- Fitting offsets by cross-fitted log-likelihood (contextual or batch calibration, as in arXiv:2309.17249) would be more stable and closer to the cited theory.
- Register the expected width of R's interval before running.

**d. P3 adjudicators are the project's own agents.**
- Claude and Codex have read the history: knapsack vs. `s0le` and which arm wins RAG at which budget. Blinding the X/Y labels doesn't remove what they already know.
- Their κ is not independent validation.
- **Fix:** use fresh sessions given only the question, alias list and answers, and keep B's 20 seeded fixtures.

**e. P3's H21-A consequence overreaches.**
- "First-listed-gold log-prob shown to be an invalid RAG endpoint" is stronger than the data allows. A real advantage alongside lower first-gold probability shows a *discrepancy*, which is A's wording.
- The "non-first-alias share high" prediction is not implied by H21-A alone. The knapsack could produce the first alias and still score lower when teacher-forced.

**f. P1's "≥ 200 fresh items per family" threshold is nearly certain to fail for LongBench.**
- [OBS:context/PROJECT_recent.md] LongBench-16K was used at full size.
- So outcome B (a blocking PI checkpoint) is close to determined in advance.
- That is still informative, but B should state the prior expectation and set per-family thresholds based on cluster counts, not a uniform 200.

### 4. Unique value worth keeping
- **P2 uses held-out train-split questions.** Diagnosing C-0020 on 500 such questions doesn't consume fresh verdict items, which interacts correctly with P1.
- **R, the offset-corrected gap ratio.** It gives a quantitative split between offset and discrimination, with thresholds set in advance.
- **Class- vs. name-indexed offsets across R17 maps.** This links C-0020 to C-0013.
- **A costed GPU fallback** for P2: about 3.3 L40S-h, capped at 5, dropping to about 1.4 h if scores are stored. A CPU Step 0 comes first.
- **The H-offset consequence.** If the knapsack's TREC lead is a class-prior shift that FP16 plus the same offsets reproduces, no fidelity-to-FP16 metric can reward it by construction. That bears directly on the about 100 failed metrics (C-0002).
- **Prereg block for P1** with known-answer checks: reproduce C-0001's intervals to ±0.05, and recover a planted +1.0 synthetic arm.
- **P1 against both comparators.** It names the false-loss probability under a true tie and the correlation across budgets.
- **P3 explicitly says 5.762 cannot resolve** (37 discordant items). This agrees with `PROJECT_recent.md` 12-02 08:31: +2.1 pp at 5.155, consistent with about +17 out of 800.

---

## Head-to-head

The two P1s are about equally sound; B's decision rules are sharper and preregistered, and A's known-answer checks are worth merging in. P2 decides it.
- A's P2 most likely stops at the coverage check, because R17 stored only two-label odds. Even with full scores it can only reject the offset account, never support it.
- B's P2 will produce data, decomposes the gain quantitatively, and avoids using up fresh verdict items. Its one mathematical error (Hand–Till M invariance) affects only a secondary metric and is easy to fix.

For P3, A's claims are more carefully limited, but B's design is runnable without the PI's time. **B is more useful for the next step.**

```verdict
preferred: B
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```

Sources:
- [Beyond Performance: Quantifying and Mitigating Label Bias in LLMs (arXiv:2405.02743)](https://arxiv.org/html/2405.02743v1)
- [Mitigating Label Biases for In-context Learning (arXiv:2305.19148)](https://arxiv.org/abs/2305.19148v1)
- [When Quantization Affects Confidence of Large Language Models? (arXiv:2405.00632)](https://arxiv.org/pdf/2405.00632)