# Blind review, iteration 31, stage S3 (competing hypotheses), thread T10 on C-0039

**Summary.** Both candidates try to explain C-0039. That claim says that at 5.155 and 5.762 GiB the knapsack allocation has more total final-hidden-state error than `s0le` (the project's J-search pick) but less error in the directions separating the likely next token from its top competitors. Candidate B is the more useful answer. It offers six distinct mechanisms, including two "boring" ones (outliers and noise). It anchors them in archived readings of this exact pair that I checked against `context/PROJECT_recent.md`, and it names a free first check plus a cheap discriminating measurement. Candidate A is careful about the geometry. But it leaves out the archived logit-space evidence that bears directly on C-0039, has no noise or artifact hypothesis, and its chosen measurement is the already-queued E-0018, which separates only two of its four explanations. B has one serious, fixable flaw: its main measurement, the K-sweep, works in logit-gap space, while C-0039 is stated in hidden-state projected-energy space.

I checked every external citation in both candidates on arXiv in this session. All four of B's papers and A's single paper exist, and the descriptions match the papers.

---

## Candidate A

### Fatal flaws
1. **It leaves out the closest archived evidence.** The project has already measured TR on this exact pair. TR is the total squared error of the centred logits against FP16, on J's 16 gov_report documents. It ranks the knapsack worse than `s0le` at both targets: 1.516e5 vs 1.427e5 at 5.155 GiB and 6.879e4 vs 6.657e4 at 5.762 GiB (`context/PROJECT_recent.md`, entry of 12-02 04:24). The rank-1 version of C-0039 also exists: the top-2 margin error dm² (H1q, graveyard G-0087). Neither appears in A. The closest previous attempt A names is G-0084 (spectral S, the repeated direction of centred-logit error). That one is less relevant than G-0085 (TR) or G-0087 (top-2 margin quartiles). Its fourth hypothesis, "the prose reversal is absent," says direct evidence is "still absent." That is true only for hidden-state projected energy. Logit-space evidence that already points against C-0039 is in the record and goes unmentioned. Under the stage rules, missing the closest work counts as a fatal flaw.
2. **No boring hypothesis about noise, outliers or measurement.** The stage requires at least one bug, artifact, tuning or variance explanation. A's fourth hypothesis is about scope: the effect exists on benchmarks but not on prose. It is not about noise. There is one quantized model per arm, 16 documents, no interval on TR, and arm gaps of 3–6 %. With that evidence, "the ordering is noise" is the leading boring rival, and A does not list it.

### Evidence problems
- I found no fabricated or misattributed citation. *Accuracy is Not All You Need* (arXiv:2407.09141) exists and is described correctly.
- The statement that E-0011 has no audited result is correct: STATE.yaml lists it as running.

### Fixable weaknesses
- **Two table columns do not discriminate.** The column "uniform random span of matched rank" predicts "follows total error in expectation" in every row. The column "full-sample own competitors" predicts "reversal at both budgets" for the first three hypotheses. Only the two donor columns separate anything.
- **The chosen best measurement is weak.** A picks Q = A − D. A is the knapsack-minus-`s0le` projected energy using each prefix's own competitors, D is the same difference using competitors borrowed from other prefixes, and Q is the gap between them. This is E-0018, which is already queued. It only runs if E-0011 (the running full-sample prose projection test) comes back positive. A itself admits it covers half of the "likely token" hypothesis. It cannot test "broad geometry" or "reversal absent" at all. So the answer adds no new discriminating measurement.
- One falsifier is hard to parse: "A resolved contrast favoring substitution at either budget falsifies the directional prediction at both budgets taken together."

### Unique value (keep in the synthesis)
- **A precise distinction between two quantities.** With V the stacked answer-minus-competitor unembedding rows and e the error at the head input, Ve is the exact change in the logit gaps. ‖Pe‖², with P = V†V, is the hidden-state energy inside their span. Rescaling the rows of V changes ‖Ve‖² but not ‖Pe‖². C-0039 and E-0018 are stated in ‖Pe‖², and B blurs this distinction.
- **The random-subspace baseline.** For a uniformly random rank-r subspace in dimension d, expected projected energy is r‖e‖²/d. This is a useful known-answer control.
- **The "likely token" mechanism.** Every gap for a given top token shares that token's unembedding row, which gives a token-specific explanation distinct from a position-specific one. A also notes that E-0018 holds the top token fixed.

### Clarity
- "Recipient" (the prefix whose error is scored) and "donor" (the prefix that lends its competitor set) are never defined.
- A uses the letter "A" both for its own name in this review and for the own-competitor energy term. That is fine inside A's own text but needs renaming in the synthesis.
- There is no explicit per-hypothesis "falsified by" line; the falsifiers are buried in prose.

---

## Candidate B

### Fatal flaws
None that would sink the main conclusions.

### Evidence problems
- **All OBS numbers check out against the record:**
  - TR values for both arms at both targets (12-02 04:24 entry).
  - dm² concordance 0.36 / 0.41, the confident-quartile values 0.54 / 0.38 and 0.50 / 0.55, and the J-like weighting at 0.05 (12-02 04:10 entry).
  - "Between-config variance only 1.2–2× paired noise" (R8 entry).
  - The RMSNorm remark (R3 entry).
- **The graveyard summaries match** for G-0001, G-0054, G-0069, G-0081, G-0084, G-0085, G-0086 and G-0087.
- **All four citations exist and match B's descriptions:**
  - arXiv:2607.27275: the paper's margin account states m′ = m + η with zero-mean η, and that "damage therefore concentrates on thin-margin decisions."
  - arXiv:2610.23182: the unembedding "dark space" paper.
  - arXiv:2402.17762: *Massive Activations*.
  - arXiv:2502.04420: KVTuner.
- **One small over-reading.** B summarizes arXiv:2610.23182 as finding that dark-space directions carry context retrieval "at later positions". The abstract describes a context-reliance signal measured from dark-space magnitude. The "later positions" detail is not in it.
- **One mismatched piece of evidence.** Under H1, B counts "top-2 dm² does no better than J at 5.762 (0.41 vs 0.45)" against the hypothesis. That number is panel-wide concordance, not the knapsack-vs-`s0le` ordering. B says this itself two sections earlier ("Nobody has reported the knapsack-vs-`s0le` ordering under dm²"). Counting it against H1 is inconsistent.

### Fixable weaknesses
1. **The main measurement switches quantity space.** M3, the competitor-set-size sweep, restricts the *centred-logit error* to the top-K tokens. That is a logit-gap quantity like ‖Ve‖². C-0039 and B's own H1 falsifier use *projected hidden-state energy* ‖Pe‖². The two differ in three ways:
   - **What the large-K end means.** As K grows past the hidden size (4,096 for Qwen3-8B), the span of the difference rows fills the hidden space. Projected energy then tends to total ‖e‖², not TR. The "built-in check" (K = V reproduces TR) is therefore a check on the logit version only.
   - **Row lengths.** Logit gaps weight directions by unembedding row length; projected energy does not. That is A's point above.
   - **Which pairs are counted.** Restricting the centred error to the top-K set counts competitor-versus-competitor pairs too. C-0039 counts only answer-versus-competitor pairs.

   The fix is to run the sweep in both forms: ‖P_K e‖² and the answer-anchored gap error. It also follows that B's "identity" argument rules out the reversal only in logit space. A hidden-state reversal is still logically possible.
2. **H4 (long-context accumulation) may be untestable on the stored data.** J's readings come from the *last 512 tokens* of each of the 16 gov_report documents (12-01 09:05 entry). Position deciles inside that window cannot show error growing over 16K tokens. B flags "documents may be too short," but the window is the actual limit. Absolute positions or a full-document pass would be needed.
3. **H3 (confident-position allocation) sits close to the graveyard.** It is near G-0001 (closed confidence restrictions) and G-0087 (H1 margin-quartile controls). B says so, which is good. Any metric derived from H3 would need G-0001's revival condition to be met.
4. **The crossing thresholds are speculative.** "Crosses to + by K ≈ 20–100" for H1 and "in the hundreds" for H2 have no derivation and should be tagged as speculation.

### Unique value (keep in the synthesis)
- **The pair-difference identity.** Σᵢ(zᵢ − z̄)² = (1/2V) Σᵢⱼ(zᵢ − zⱼ)². So TR is the average squared error over all token-pair logit gaps. In logit space, the reversal therefore needs protection of *plausible* pairs specifically.
- **Archived readings of this exact pair:** the TR values, and the dm² reading that is free to read from `save/spec/Qwen3-8B_H1q.jsonl`. B's M0 (that dm² read) is the right zero-cost first step.
- **Three rivals that change the solution space:**
  - H2: a shared "plausible-vocabulary" subspace, so the tail of roughly 150k never-plausible tokens inflates TR.
  - H3: allocation across positions rather than across directions.
  - H4: KV error accumulating with position.
- **The boring hypotheses:** H5 (a few outlier positions or massive-activation channels dominate the total) and H6 (noise from one quantized model per arm, 16 documents, no interval).
- **The observation that E-0018 separates only H1 from the rest.** H2 through H6 all predict an own-minus-donor contrast near 0. This should change how much weight the thread puts on E-0018.
- **Honest costs.** About 0 GPU-hours if E-0011 stored per-position states; otherwise about 1 GPU-hour, an estimate B says has no timing record behind it.

### Clarity
Good overall. The summary comes first, IDs are explained, and numbers have baselines. Two spots to tighten: "J's own tail" should say "the last 512 tokens of each of the 16 gov_report documents," and the abbreviation "TR" should be spelled out before the formula.

---

## Head-to-head
B is more useful for the next step. It covers the required boring rivals and uses archived evidence that already points against C-0039. It shows that the queued E-0018 can only confirm H1. It also proposes a free check (M0, the dm² ordering of this pair) and a cheap multi-way measurement (M3 together with margin and position strata). A's lasting contribution is the distinction between ‖Ve‖² and ‖Pe‖². The synthesis should adopt that distinction to fix B's K-sweep, which should report both forms, with projected energy as the primary one for C-0039.

```verdict
preferred: B
fatal:
  A: ["omits the archived TR (centred-logit squared error) and top-2 dm2 readings of the same knapsack-vs-s0le pair (G-0085, G-0087), which already bear against C-0039 in logit space", "no boring hypothesis about noise, outliers or measurement despite one quantized model per arm, 16 documents and no interval on the archived ordering"]
  B: []
fabrication_suspected:
  A: []
  B: []
```