**Closed quantity.** Every attempt outputs one thing: a per-head state width table at 7 MB, chosen by a non-negative per-head price (facts.md:21). I do not choose it here.

## 1. Evidence
- Equal-byte plans span 80.3–89.6 on the 634 items against 92.4 for exact state, and 53.0–69.2 % unfinished (facts.md:6-11).
- Forced KL does not order them: W5S 0.028 is "closest" and worst; HX1017 0.040 is best (facts.md:7,11).
- The lasting shift comes from error renewed at each write, not from stored error, which is forgotten in 500–1,000 tokens (facts.md:17).
- That shift is constant in sign over time, opposite between plans, and odd: reversing HX1017's error reverses it (odd −0.22, even +0.02; facts.md:17).
- Layers cancel: HX1017's shift grows to −0.37 when layers 11/12/14 are made exact (facts.md:16).
- W5S shows no cue shift yet does not finish (facts.md:18).
- Every failed cost (output error, Eq. 8, KL, JSD) is even in the error (facts.md:21). An even price cannot represent an effect that is odd and cancels across layers.
- Outside the project: with bf16 state, round-to-nearest drops updates below 0.5 ULP, Gated DeltaNet models "lose state decay in their slowest heads", and they hit the token cap more often ([arXiv 2612.29580](https://arxiv.org/abs/2612.29580), abstract; cited at facts.md:23). I read only the abstract.
- The project's own search log records that nobody has linked rounding, effective decay rate and reasoning length for low-bit codecs (knowledge/literature/searches.jsonl:859, 1249).

## 2. Question, then problem
The question in question.md is largely answered by facts.md:14-17: the effect runs through r, and it is signed. A better question for G-80 is: which component of the renewed write error carries the signed effect?

The project would act differently under each answer:
- **(a) State-proportional (a gain error).** A width price is the wrong tool; the error can be nulled at any widths.
- **(b) Fixed offset.** It is a codec constant to subtract.
- **(c) Uncorrelated residue.** Only then is an even price right in principle, and the failure lies in how it is propagated.

**Problem.** At equal bytes, plans built without accuracy lose 7.6–12.1 points to exact (DB7 82.0, W5S 80.3 against 92.4). The best plan, HX1017, was kept only after accuracy runs (facts.md:12). The noise of the cheapest scorer is about ±0.08 on cue log-odds (facts.md:12) and about ±3 points on accuracy (tried.md, E-0169). The gain available without benchmark answers is unknown; its ceiling is exact state at 92.4.

## 3. Hypothesis
**Cause.** A quantizer inside a leaky loop acts, to first order, as a signed gain on the memory. This is the Bussgang decomposition from communications: "the output is equal to a scaled version of the input plus uncorrelated distortion" ([arXiv 2005.01597](https://arxiv.org/abs/2005.01597), abstract).

Write each head's renewed error at write t as `e_t = γ_h·S_t + Ē_h + n_t`, where S_t is the pre-rounding state:
- `γ_h` is positive where rounding stalls decay. This deadband is the classic recursive-filter effect "caused by rounding of the quantization of products within the filter" ([US4195350](https://patents.google.com/patent/US4195350)).
- `γ_h` is negative where clipping shrinks the state.
- A gain error changes the head's retention from a to a(1+γ), and the loop multiplies it by its memory length of 500–1,000 writes (facts.md:17).

This predicts the four observations that even prices cannot: oddness, constant sign, opposite sign between plans, and cancellation across layers. It also allows W5S: the cue set reads one projection of the gain pattern, and a plan can have a large gain pattern that the cue set does not see.

**Strongest rival.** The uncorrelated part n_t drives free-running trajectories apart (one width exchange perturbs every long generation; tried.md, E-0146). The signed cue shift would then be a side effect, which fits the two thirds of the gap that is not cue mass (facts.md:15).

**Cheapest intervention that separates them.** It uses existing tools (facts.md:22).
1. On the 32 forced texts, record per head and write `<e_t, S_t>`, `‖S_t‖²` and the running mean of e_t, for DB7, HX1017, W5S, W5E and HG7. Regress to get γ_h and Ē_h. This is about five replay cells at roughly 5 minutes each.
2. In exact arithmetic with no rounding, inject each component alone at every write: γ_h·S_t only, Ē_h only, n_t only. That is 3 components × 3 plans × 32 rows, about 15 minutes. Read the cue and `</think>` shifts.
3. Only if step 2 passes: run the γ-only arm of W5S free on the 200 prompts and count unfinished. Its cost is one 16K cell, which my files do not state.

**Results that kill it.**
- The γ-only injection reproduces less than half of DB7's +0.22 or HX1017's −0.19.
- The summed γ over layers 11/12/14 does not have opposite sign in DB7 and HX1017.
- W5S's γ-only free run stays near exact's 56.0 % unfinished instead of near 69.2 %. That retires the W5S half and leaves the rival.

**Recovery after the failed designs.** How much of the remaining loss this recovers is unknown until step 2. The simplest control is the Ē-only arm; if it carries the shift, the fix is a stored constant and no theory is needed.

## 4. Idea (one, conditional on step 2 passing)
```
- name: Loop-gain-neutral decode (Bussgang trim)
- cause: per-head signed gain of the in-loop quantizer, amplified by retention;
  https://arxiv.org/abs/2005.01597 (decomposition),
  https://patents.google.com/patent/US4195350 (deadband in recursive filters)
- decision made wrongly today: widths are moved to control an effect that is not
  a function of width alone but of the product (gain error x memory length);
  HX1017 and DB7 differ in sign, not size, at the same bytes.
- rule: keep any width table. Per head, fold c_h = 1/(1+γ_h) into the scalar the
  kernel already multiplies at the state update (decay gate, or the dequant scale
  where the head is fully stalled), with γ_h from step 1 on off-benchmark text.
  Calibrate at the operating point: re-measure γ_h under the trimmed plan, two
  passes.
- concrete case: DB7, layers 11/12/14. Today the cue shift is +0.241 and falls to
  0.009 when those layers are exact (facts.md:16). The trim targets the same
  0.24 with those layers still quantized, by cancelling only their γ term.
- cost: 0 bytes; 0 added operations per token if folded into an existing
  per-head scalar (to be shown on the packed engine with tok/s, charter D3);
  about 1 GPU-h of calibration.
- prediction: DB7 + trim cue shift |.| <= 0.08 (the noise). Accuracy unknown;
  measure unfinished on the 200 prompts first. Ceiling = exact state: 92.4 on
  the 634 items, 56.0 % unfinished. Incumbent HX1017 89.6 / 53.0 (facts.md:6-7).
- known risk: on MATH alone exact scores 78.4 against HX1017's 86.4
  (facts.md:6-7). HX1017's error helps there, so a neutral gain should lose
  MATH points while gaining on the 634 items. Using the sign on purpose would
  be a tuned knob and is not proposed.
- retires it: the trimmed DB7 keeps |cue shift| > 0.12, or unfinished stays
  within noise of 67.5.
- control with the same gain if the cause is wrong: quad subtractive dither at
  the same widths (the current control; tried.md, E-0170 / E-0175). It also
  removes the correlation but adds variance; it lowered Zebra finished accuracy
  from 97.5 to 85.7.
- nearest published: 2612.29580 decides the rounding rule (stochastic on stalled
  updates) or an fp32-scale format for bf16 state. This keeps deterministic
  nearest rounding at 2-4 bits and cancels only the measured linear term.
- repeats in tried.md: none. E-0175 (stochastic rounding, Weyl) and E-0170
  (dither) randomise the error; this adds no noise. "Deferred old-state
  transformation" (not run) reduces how often re-rounding happens; this leaves
  the schedule alone.
```

Not verified: whether the deployed codec's per-write re-encode (read-shaped rounding; E-0190/code/br190.py:2) already rescales in a way that makes γ_h time-varying. Step 1 shows this as drift of γ_h across the 4,096 tokens; if it drifts, a constant c_h is insufficient and the idea stops there.

Needs the user: the published "deterministic fp32-scale format" (2612.29580) carries the per-head scalar decay exactly in a stored scale, so decay never touches the codes and the deadband cannot occur. The published version is for bf16; I did not check whether our codec already does this at 2–4 bits. Whether it fits "same measured bytes, hardware-friendly" (G-97, CHARTER D1) depends on how often codes must be renormalised, which is not in my files. Cheapest check: count per head how many writes pass before the accumulated decay halves the range (CPU, from recorded gates).

Sources:
- [The Bussgang Decomposition of Non-Linear Systems (arXiv 2005.01597)](https://arxiv.org/abs/2005.01597)
- [US4195350A: eliminating deadband in digital recursive filters](https://patents.google.com/patent/US4195350)
- [Cannot Forget, Cannot Stop (arXiv 2612.29580)](https://arxiv.org/abs/2612.29580)
- [LinQuant (arXiv 2610.39418)](https://arxiv.org/abs/2610.39418), abstract checked only; it does not say whether it corrects effective decay, so it is not used as a claim.
