**Review summary.** Both candidates propose the experiment C-0032 asks for: re-quantize the two unchanged allocations (the knapsack and `s0le`) under three matched AWQ calibration draws at 5.155 and 5.762 GiB, then read off the spread and sign of the paired gap. Neither has a fatal flaw or a suspect citation. A is more useful as the next step. It names the nearest previous attempts, as the directives require. It has a sanity check that tests the quantizer itself, gives a cost estimate and a cheap gate, and raises the rules question about reusing the knapsack config. B contributes a stricter inferential rule and a better uncertainty treatment, and both should carry into the synthesis.

## Candidate A

**Fatal flaws.** None.

**Evidence problems.**
- I checked the cited ledger items and they are supported:
  - The `jkqk` remark is in G-0144 (q/k split; "q/k also changed the AWQ scale tuple").
  - The two calibration studies (arXiv:2311.09755, arXiv:2405.20835) are listed as verified in RESEARCH.md. A correctly keeps them out of any refs block because it did not re-verify them this session.
- The cost figure of about 2.75–3 A100-h per full verdict is extrapolated from one PROJECT_recent entry. A labels it as an inference, which is acceptable.

**Fixable weaknesses.**
1. **The replay check uses the wrong reference model.** The check "draw-0 replay must reproduce json_kv −6.06" uses the `s0le` model at 4.548 GiB, and that model is not among the re-quantized arms. The replay should instead reproduce the stored gold log-probs of the four 5.155 / 5.762 GiB archived models under `search/save/logit/`. Otherwise the check needs a ninth model.
2. **The Stage-1 gate is not derived from anything.** The gate is "draw-to-draw change in arm-mean gold log-prob ≥ 0.2 × the arm difference". C-0032 is stated in macro points of generated-answer accuracy, and a log-prob ratio has no derived link to whether that macro sign flips. The 0.2 and 0.5 thresholds are uncalibrated constants. A stage-1 "weakened" verdict could therefore discard a real macro reversal, which would happen if a few near-margin TREC or json_kv items flip. The fix is to gate on the predicted flip count of near-margin items, or to label a gate failure as "not tested", not "weakened".
3. **No item-level uncertainty.** A ignores evaluation-item uncertainty on the per-draw gaps. A reversal with overlapping intervals would be over-read as support.
4. **The parent question is not linked.** C-0015 (the open question on how much the AWQ draw changes verdicts and paired differences) is never mentioned.

**Unique value.**
- It names the nearest previous attempts (FAC and `jkqk`) and checks the graveyard.
- It flags the rules question about the knapsack (unchanged comparator under a common perturbation).
- It identifies the unknown calibration setup (corpus, sample count, seed) as a prerequisite, with the cheapest check.
- The replay check tests whether the quantizer is deterministic.
- It compares how often items flip between draws within an arm against how often they flip between arms.
- Proposal 2 measures per-layer weight perturbation as a near-free add-on.
- It states what each outcome means for C-0003, C-0023, T01 and T02.

**Clarity.** Mostly clear. "Taskwise Holm correction per G-0141" is not explained. Calling `s0le` the "J-search pick" needs one more phrase defining J.

## Candidate B

**Fatal flaws.** None.

**Evidence problems.** None. B makes no external citations, and its `[OBS]` tags match the charter and the claim text.

**Fixable weaknesses.**
1. **No nearest previous attempt and no graveyard check.** Both are required by the 2026-12-02 directive.
2. **The sanity check never tests the quantizer.** Passing identical outputs through the pairing pipeline only tests the analysis code. Recovering the published gaps from archived outputs also never touches the quantizer. Nothing verifies that the re-quantization path reproduces the archived draw, and that is the main way this experiment could silently fail.
3. **No cost estimate and no gate.** "At most 64 GPU-h, 8 GPU-h per evaluation as break-even" is a budget, not an estimate. B commits the full cost without a cheaper stage that could stop early.
4. **Unaddressed issues.**
   - B does not address the rules question about reusing the knapsack config.
   - B does not ask how calibration is actually configured in the codebase.
   - Like A, B never mentions C-0015.
5. **Only one proposal.** This is allowed ("up to 3"), but B's "why it beats the others" section compares it against straw alternatives it never proposed.

**Unique value.**
- It gives a three-way decision table that includes an explicit "magnitude changes without reversal, or imprecise" outcome, which keeps C-0032 open.
- It counts a reversal as support only if the paired item intervals resolve the opposing signs.
- It resamples question clusters jointly across arms, draws and budgets, with simultaneous intervals for the six gaps.
- It reuses archived draw-0 cells only after provenance, hash and hardware alignment is verified.
- It notes that reused verdict items carry no fresh success claim.

**Clarity.** The text is dense, and every sentence is tagged `[INFER]`, which carries little information. "S7/S8" is explained. `s0le` is explained only as "selected by prose search".

## Head-to-head

A is more useful for registering the experiment next. It checks rules and prior attempts, verifies that the quantizer reproduces the archived models, estimates cost with an early stop, and adds a near-free mechanism probe. B's decision rule is statistically more careful: a reversal counts only when the item intervals resolve it, and B allows an "imprecise" outcome. The synthesis should use A's design with B's inference rule, and should fix A's replay target and its log-prob gate.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```