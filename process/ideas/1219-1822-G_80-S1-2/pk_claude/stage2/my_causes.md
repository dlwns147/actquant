I found two causes; the main finding is that the 4.45-bit loss is almost entirely runs that never finish, not wrong answers. Under 900 words below.

## What the trial contradicts

- **A1 (growth bound): the assumption failed.** A1 assumed the heads whose state norm runs away (22/16 and four others) carry the loss. It forecast +3 ± 3 pp over DB7 on MATH and got −1.94 ± 0.98, a miss of −4.94 pp (−4.37 on ZebraLogic). The sham control raised five *non*-drifting heads and beat A1 by 4.46 pp (CI [−7.06, −1.86]); its gain over DB7 was +2.53 pp, post hoc. This fits E-0158: removing the norm growth made direction error worse (0.71 vs 0.41) and output JSD worse (0.029 vs 0.011). Norm runaway is not the loss channel.
- **B1 (replay search): the assumption is unconfirmed.** B1 assumed that lower forced-prefix JS picks exchanges that improve free completion. It found one 2-head exchange and gained +1.40 ± 1.01 pp against a forecast of about +4. Its errors on resolved pairs equal Eq. 8's (2/8 MATH, 0/5 ZebraLogic).

## What the flat breakdowns rule out

- **Not wrong answers.** Among finished MATH rows, 96.3–97.5% were right in every arm. Arm differences equal differences in cap share (42–74%). Wrong reasoning on MATH is ruled out; ZebraLogic G7 (73.4% right when finished) is the exception.
- **Not retrieval from the input.** RULER-hard is flat at 91.17–91.33%. Those outputs are 16–39 tokens, so the state is folded only a few times during decoding.
- **Not a search that never arrives.** All 930 MATH items were drawn from bins where the reference run finished. In E-0153 p5, 72–80% of extra capped rows state the right value early (median about 3.3K tokens) and then keep re-checking. Only 2.8% never conclude.
- **Raw outputs show the same.** In 11 of 12 E-0168 pairs (1072, 1104, 1051, 1012, 1140) the losing arm hits the cap after writing the right answer. Its re-checks question the *problem statement*: "Wait, could the prompt be…", "What if the question implies…".
- **Correction to the evidence sheet.** E-0136's "100% under 8K" bins are built from each item's own generated length, with capped items in a separate bin. So that record cannot show whether the loss depends on length.

## C1 — repeated re-rounding corrupts what the state holds from earlier text

**Mechanism.** Every method so far picks a per-head width vector; that choice is closed to me. Whatever the widths, the codec re-encodes the *whole* retained state at each fold (every 8 writes with PW-S8), with scales taken from the already-quantized state. Over 16K tokens that is about 2,000 re-roundings of the problem content and of the answer the model wrote. In long-memory heads the errors add up like a random walk:

  E_t ≈ σ_b² · N_t,

where σ_b² is the per-fold rounding variance at width b and N_t = t/8 is the number of folds by token t.

With 491 of 768 heads at width 2, the late recurrent copy of the problem and the conclusion disagree with what attention re-reads. Verification does not settle, the model keeps re-checking and hits the cap. Moving 20 KB of widths changes σ_b on a few heads but not N_t, so the gain is bounded. Going to ≥4 bits everywhere (5.79 bits/value) lowers own-rounding error by e^(−0.84−1.21) = 0.13 (E-0166), so variance falls to about 0.017×. That fits the gap closing to −1.25 pp.

**Predicts.** If the log ratio of `</think>` probability scales with E_t, then a 0.40 ratio at a 14K stop point (fitted as in C2) implies exp(−0.91 × 256/1750) = **0.88 at a 2K stop point**. The ratio is the stop probability under DB7 divided by that under FP32 state, on the same FP32 trace teacher-forced up to its own stop. The excess cap rate should rise with the A0 length bin: 12–16K at least 2× the 2–4K bin.

**Refuted by.** The deferred FP32 stop-mass step showing a ratio that does not depend on stop position, or E-0168 `rows168.jsonl` joined to the A0 bins in `manifests.json` showing flat cap rates.

**Explains.** Re-checks that question the prompt (1072, 1104, 1051, 1012). RULER being flat. The size of the cliff. A1's failure, since the norm is not the content.

**Leaves unexplained.** 1072 entering its loop around 2K tokens, where little error has built up.

**Share.** The largest equal-byte reallocation gain recorded is 9.17 pp (HX1017) of a 30.62 pp deficit. So ≥70% of the deficit is out of reach of width choice; C1 claims that remainder (derived).

## C2 — state error weakens the stop decision at each point where the model could stop

**Mechanism.** Every price so far averages error over tokens of prose with no stop decisions in it: Eq. 8 on WikiText NLL, JS, drift. The decision to stop is a rare event with a small margin, read from a few directions of the state. Quantization noise lowers its probability at every conclusion point, whether near or far from the prompt. The re-check text that follows is written into the state and makes the next re-check more likely. This cause does not depend on how much error has built up.

**Predicts.** Model stopping after the stated answer as a constant hazard. The median answer comes at 3.3K tokens, leaving 13.1K to the cap.
- FP32 cap share ≈ 1 − 75.21/97 = 22.5%, so h_fp = 1.492/13.1 = 0.114 per 1K tokens.
- DB7 cap share = 54.8%, so h_q = 0.602/13.1 = 0.046 per 1K tokens.
- The stop-probability ratio is about **0.40 at every stop position**, 2K and 14K alike; C1 predicts 0.88 at 2K.
- Arms should differ only in capped rows whose text contains the right answer.

**Refuted by.** The same stop-mass record showing a ratio near 1 at short stop points, or no difference in the strict (boxed-answer) share of capped rows between arms.

**Explains.** 1072 and 1104 (the loop starts right after an early answer), all 12 G7 cases in E-0136, and the fact that arm differences sit almost entirely in cap share.

**Leaves unexplained.** The 17–24% of extra caps that state a wrong conclusion. ZebraLogic G7's 73% accuracy among finished rows. Why a 2-head exchange (HX1017) moved accuracy by 9 pp.

**Share.** 48.2% [32.3, 61.6] of the excess caps by the broad conclusion detector and 7.2% [3.9, 10.7] by the strict one (measured). Excess caps are about the whole deficit, because 96.8% of DB7's finished rows are right (measured).

```causes
causes:
- {id: C1, mechanism: "The codec re-encodes the whole retained state at every PW fold (~2,000 times over 16K tokens), with scales from the quantized state; rounding error builds up like a random walk (E_t ≈ σ_b²·t/8) in long-memory heads and corrupts the problem and the stated answer, so verification never settles, re-checks run to the cap; width choice changes σ_b on a few heads, never the fold count", predicts: "DB7/FP32 stop-probability ratio on teacher-forced FP32 traces ≈0.88 at a 2K stop point vs ≈0.40 at 14K (log ratio ∝ folds 256/1750); excess cap rate in the 12–16K A0 bin ≥2× the 2–4K bin", rival_predicts: "C2: ratio ≈0.40 at every stop position; cap excess set only by the tokens left after the answer", refuted_by: "FP32 stop-mass step showing a position-flat ratio; E-0168 rows168.jsonl × manifests.json A0 bins showing flat cap rates", share: "≥70% of the 30.62 pp MATH deficit is out of reach of width reallocation (max recorded gain 9.17 pp), claimed by C1 (derived)"}
- {id: C2, mechanism: "Every price averages error over prose with no stop decisions; quantization noise lowers the small stop margin at each conclusion point regardless of position, and re-check text written into the state makes the next re-check more likely; finished answers stay correct", predicts: "constant stop hazard after the answer: h_fp = −ln(0.225)/13.1 = 0.114 per 1K vs h_DB7 = −ln(0.548)/13.1 = 0.046 per 1K, so stop-probability ratio ≈0.40 at every stop position, including 2K", rival_predicts: "C1: ratio near 0.88 at 2K, falling with position", refuted_by: "FP32 stop-mass step showing a ratio near 1 at short stop points, or no arm difference in the strict boxed-answer share of capped rows", share: "48.2% [32.3, 61.6] of excess caps (broad detector), 7.2% [3.9, 10.7] (strict); excess caps ≈ the whole deficit since 96.8% of DB7's finished rows are right (measured)"}
```

Needs the user: the most direct test of both causes is the FP32 stop-mass measurement that was deferred (teacher-forced stop probability at the reference's own stop points, binned by position). It changes no allocation, so it falls under the "experiments only if modeling needs them" rule (D-138). The cheapest check that it is worth running is to bin E-0168's existing `rows168.jsonl` cap outcomes by A0 length on the CPU first.
