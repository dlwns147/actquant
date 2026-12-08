# Phase B: blind review of candidates A and B (S2 problem discovery, iteration 1)

Checks done this session:
- read CHARTER, directives, STATE, `claims.jsonl`, and the relevant lines of the graveyard and ledger;
- read `PROJECT_recent`, `R9_codex.md`, `R17_claude_poc.md` and `R18_review_by_codex.md`;
- ran web searches on the citations most at risk.

---

## Candidate A (lens: boundary exploration, six problems)

### 1. Fatal flaws
None found. P1's main arithmetic holds, and so does P2's premise that realization variance has never been measured.
- **P1 arithmetic.** The CI half-widths in C-0001 give SE 1.49/3.92 ≈ 0.38 and 1.37/3.92 ≈ 0.35 [OBS: C-0001]. Joint 80 % power over two tests needs about 0.894 power per test, so z ≈ 1.25. SE × 3.21 gives 1.22 and 1.12. The chance of at least one spurious significant loss over 8 tied budgets is 1 − 0.975⁸ ≈ 0.18. All of this checks out.
- **P2 novelty.** I grepped the graveyard and the context for seed, realization and calibration-draw tests. G-0099/G-0100 are about benchmark seeds in the decision, not the AWQ weight draw. Nothing else is close.

### 2. Evidence problems
- **P1 mis-describes the 0.183 SE.** A calls it "pooled over four budgets". `R9_codex.md` says the SE comes from the all-budget contrast: ten budgets, six of them on HELMET-50, "grouping repeated appearances of a task–prompt pair across budgets". The conclusion survives: 0.183 is not a per-budget SE, and the per-budget SE implied by C-0001 is about 2× larger. Only the "×2 ≈ 4 budgets" explanation is wrong.
- **P2 cites details from arXiv:2608.15046 that I could not confirm.** The paper exists: *Certifying Compressed Language Models: An Audit and a Statistical Toolkit*, August 2026. Its design does use five calibration seeds per cell, with GPTQ and AWQ paired on the same seed. But I could not confirm the specific "5 of 8 cells reversed, churn ≈ 5× net delta" in any snippet. A marks it "abstract only", so this is an unverified detail, not a suspected fabrication.
- **P2 code reference.** The `awq.py:42-51` reference (pileval, seed 42) is not in the bundle, so I could not check it.
- **Other citations.** These exist with the titles given: 2607.08734 (*Illusion of Equivalency*, July 2026) and 2505.20276 (Mekala et al., EMNLP 2025). The rest are well-known papers with correct ids: 2407.09141, 2311.09755, 2405.20835, 2406.10229, 2508.13144, 2505.09388, 2410.02694, 2308.14508, 2502.04420 and 2407.21018.
- **NeurIPS listings without arXiv ids.** A correctly keeps them out of [FACT] tags and out of the refs block.
- **Ledger numbers check out:** 1.10 vs 1.08 (MAD), 2.54 (sgap), and D_zero 0.92 / 0.27–0.41.

### 3. Fixable weaknesses
- **P1 uses the wrong contrast's SE.** It uses the SE of the knapsack − s0le contrast as a proxy for the SE of new procedure − knapsack. If a new pick lies closer to the knapsack in output space, the paired SE is smaller, and the required lead of about 1.1–1.2 is overstated. The CPU check should also report the MDE under a range of plausible paired correlations.
- **P2's Stage-A gate ignores item noise.** It fires if the range of the TREC mean across 3 draws is ≥ 50 % of the gap; at 5.762 that is about 3.9 points. With about 175 unique TREC items, paired item noise between two realizations is of the same order. The gate should compare the realization range against a paired item-bootstrap null, not against a raw range.
- **P4's experiment does not cross the boundary it names.** The title is "past the native context boundary", but Qwen3's native window is 32,768 tokens, so a 32K HELMET run is at the boundary, not past it. A real test needs 48–64K (YaRN). Without that, P4 measures plain length transfer, which overlaps the Nov 20–22 rows.
- **P5 sits next to optimizer's-curse rows that were closed three times.** A's distinction (trajectory, not held-out shrinkage) is thin, and A itself rates P5 as mostly engineering.
- **P3 needs a cleaner reference measurement.** C-0008's FP16 numbers came from L40S, while the panel verdicts came from A100. A's proposed new FP16 run on A100 fixes this, but A should say that the L40S/A100 mix is why the run is needed.

### 4. Unique value (should survive into the synthesis)
- **P1 (zero GPU-h).** The §7 test may be unpassable at the current verdict size. In addition, the LongBench part (3 of 8 families) has no fresh items. Either point would turn a later "kill at 60 % budget" into a design artifact rather than evidence. This is the most decision-relevant item in either candidate.
- **P2.** AWQ realization variance at a fixed allocation is a never-measured, admissible check that uses s0le only and no knapsack parts. It is also one of the few hypotheses that could explain about 100 failures at once. The non-monotone trec_coarse result for s0le (72.6 / 74.9 / 78.3 / 69.1) is a fair motivating observation.
- **P3.** Mapping where fidelity to FP16 stops tracking task score (the budget b*) sets a scope limit for every FP16-referenced metric still allowed.

---

## Candidate B (two problems, both retrospective diagnoses of knapsack wins)

### 1. Fatal flaws
- **Problem 2 (RAG) builds on a reversal the record does not establish.** B cites `R18_review_by_codex.md`, but that same review states that at 5.762 the RAG advantage is "7 net correct answers in 800 … exact paired discordance test p = .324". The 12-01 22:03 per-task Holm table also has no significant RAG cell at 5.762. B's problem ("lower gold probability accompanies better factual answers") therefore explains a generated difference that is indistinguishable from zero. B calls the differences "small" but leaves out the p-value from its own source. Once that is restored, the observation is mainly a mismatch between the logit probe and the scoring rule, which R18 had already diagnosed.

### 2. Evidence problems
- **Problem 1 misses the closest existing work.** B lists only arXiv:2407.09141, but the class-offset vs discrimination question is the label-bias / contextual-calibration problem.
  - The project's own R17 literature check (`R17_claude_poc.md:23-30`) already lists Zhao et al. 2021 (majority-label bias, contextual calibration), Fei et al. 2305.19148 and surprise calibration 2506.12796.
  - It also names "a content-free label-prior reading" as the follow-up.
  - *Calibrate Before Use* (arXiv:2102.09690) is the canonical source for "adding a constant to s_ab", and B does not cite it.
  - B also does not name AUDIT1's hypothesis (2), "evidence gain g vs label bias b", as the nearest project attempt. The 12-02 directive requires that.
- **B's file links point to `/tmp/fl_4v61mwmf/...`, a different sandbox.** They are broken but do not look fabricated.
- **Numbers that check out:** TREC 0.680 / 0.789 / 0.599 / 0.539 match C-0008; the R17 same-string and same-class figures match the notes on C-0012; RAG +2.0 popqa and −0.5 NQ match R18; 2109.05289 is Si et al., EMNLP 2021, with the correct title.

### 3. Fixable weaknesses
- **Problem 1 is likely underpowered.**
  - It is one task with about 175 unique questions and 6 coarse classes, so many class pairs have few questions on each side.
  - B says nothing about power for its pairwise-ordering estimate.
  - It is also not clear that R17's legal-set scores cover every class pair: R17 restricted the legal set to the labels present in the demonstrations.
- **Both problems are anchored on the knapsack-vs-s0le target cells.** The project's Codex self-diagnosis (12-01 22:34) and AUDIT1 identify that framing as a known failure: J is near chance across all arm pairs, not only at these cells. B does not address that.
- **Required sections are missing.** "Fundamental vs engineering" and "what would make it a non-problem" are only implicit in both problems.
- **B's ranking uses only 2 of the up to 6 allowed slots and does not compare costs across items.**

### 4. Unique value
- **Pairwise ordering vs class offset as the readout for the "knapsack beats FP16 on TREC coarse" anomaly.** It is offset-invariant and probably costs 0 GPU-h if R17's complete-label scores were saved. It is a sharper follow-up to R17 than anything in A. It would pair well with A's P3, since it is the per-class version of "different model, not degraded".
- **The complete-answer, both-arms teacher-forcing protocol for distinct-entity flips** is a sound measurement fix to keep for future logit readings. It should be applied only where the generated difference is resolved.

---

## Head-to-head

**A is more useful for the next step.**
- A's P1 is a zero-GPU check that decides whether §7 can be passed at all. Its P2 is a cheap, admissible identifiability test that could account for the whole failure history.
- B's two items explain individual tasks at the two declared loss cells. One of them (RAG) rests on a non-significant difference that B's own source reports as p = .324.
- B's TREC pairwise-ordering idea is worth folding into the synthesis as a sub-check under A's P3.

```verdict
preferred: A
fatal:
  A: []
  B: ["Problem 2 (RAG) explains a reversal its own cited source reports as non-significant (7 net of 800, p=.324); no RAG cell is significant at 5.762"]
fabrication_suspected:
  A: []
  B: []
```

Sources: [arXiv:2608.15046](https://arxiv.org/pdf/2608.15046) · [arXiv:2607.08734](https://arxiv.org/abs/2607.08734) · [arXiv:2109.05289](https://arxiv.org/pdf/2109.05289) · [arXiv:2505.20276](https://arxiv.org/abs/2505.20276) · [arXiv:2102.09690](https://arxiv.org/abs/2102.09690v2)