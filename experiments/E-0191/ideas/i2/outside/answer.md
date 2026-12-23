I've written the proposal below. Its core claim is that equal-byte state plans differ mainly because each plan accidentally changes how fast each head forgets and how much of each new write it keeps, not because of rounding noise. The proposed fix removes that distortion in the codec at no extra bytes.

---

## 1. Evidence

- **What fails is finishing.** Plans fail by not finishing the thinking, not by finishing wrong. At 7 MB, the share of 200 non-benchmark prompts × 2 seeds finished by 16,384 tokens is: exact 43.8, HX1017 47.2, DB7 33.8, W5S 30.8 (facts.md:27). Finished answers are right 96–100 % of the time (facts.md:19).
- **The cause is a per-head gain, not noise.** In run r48, exact state plus HX1017's per-head write gain finishes 53.5 %; with DB7's gain it finishes 40.8 %. That is +12.75 [9.25, 16.5] of the deployed gap of 13.5 (question.md:9). Yet 87–98 % of the error energy is unsystematic noise (facts.md:30).
  - Block test: HX1017's stronger forgetting in layers 7–10, 15 and 16 carries 11.0 of its 15.3-point lead over W5S (facts.md:31).
  - Mechanism on record: 2-bit heads lose old content. Slow heads keep old content but lose about 1/4 of each new write and of the decay (facts.md:30).
  - Counter-case: for W5E the gain-only forecast missed (46.2 predicted, 31.5 deployed; facts.md:31).
- **Removing the gain has never been measured.** The "trim" arm divided each head's whole stored state by (1+γ_h) after every write (code/gain191.py:1). Its runs were invalid because the state blew up (question.md:9). So the gain was only ever added to exact state.
- **The quantity every attempt chooses is the per-head state width.** I treat it as closed.

**Outside source.** Bussgang's theorem says a nonlinearity (such as a quantizer) acting on a Gaussian input has a correlation with that input equal to a constant C times the input's own correlation; C depends only on the nonlinearity (https://en.wikipedia.org/wiki/Bussgang_theorem, "Theorem statement"). Low-resolution receivers estimate that gain and remove it (arXiv:1602.01139: a "channel estimator based on Bussgang's decomposition").

Fixed-point recursive filters show the same failure as our slow heads, called deadband. The product (1−a)(x−y) rounds to zero, so a filter with a = 0.9 stalls at 4 instead of decaying to 0 (US4195350, Table I, https://patents.google.com/patent/US4195350A/en).

In both fields the quantizer is modelled as a designed gain plus noise, and the gain is compensated rather than left to the bit-width.

## 2. Question, then problem

The question as posed (closing probability h versus other tokens r; signed or not) is largely answered on record. h carries 1.2 of 13.5 (facts.md:14), and the shift reverses with the sign of the error (facts.md:17).

The question that changes what the project does is: **once each plan's per-head gain is restored to the exact model's, how far apart are equal-byte plans?**

- **Spread collapses (under ~5 points):** widths only buy noise, and a width cost has to price noise alone. Bytes can then be cut, or moved to KV for D1, at no loss.
- **Spread stays (about 16 points, 30.8–47.2):** the gain story is wrong, and noise placement is the cause, as the W5E miss suggests.

The comparison can tell these apart. The CI half-width of one arm on this set is about 4 points (r48 intervals).

**Problem.** Every published state method sets the gain as a by-product of width:
- 2612.29580 upgrades slow heads to fp32 (map.jsonl:531).
- 2610.15709 changes the rounding rule and adds a low-rank bypass, which costs bytes (map.jsonl:528).

Our own rounding line is closed (tried.md:39). The upper bound of the effect is the deployed finishing spread of 16.4 points, of which the gain explains 12.75 in the adding direction.

## 3. Hypothesis

- **H:** equal-byte plans differ through the codec's per-head linear law of one write (decay kept, new write kept), not through noise.
  - Trim blew up because it multiplied the noise inside the loop by 1/(1+γ) at every step.
  - Correcting the transition coefficients before rounding does not amplify stored noise.
- **Rival R:** plans differ through where the unsystematic noise lands. The gain only stands in for that, as W5E shows.
- **Deciding test:** deployed finishing of DB7, W5S, W5E and HX1017 with the compensation described below.
- **What kills H:** compensated DB7 at or below 38 (deployed 33.8 plus the CI), or a spread across plans above 10 points.
- **Simplest control:** the same compensation with its constants shuffled across heads within each layer (same per-layer mean). If the control gives the same gain, the cause is a generic change in forgetting, not fidelity of each head's law.

## 4. Idea: a law-matched state codec (Bussgang compensation in the transition)

**Wrong decision of the strongest method.** HX1017 + RSR, like GGA+PW and PACE, lets the bit-width decide each head's effective decay and write gain. The facts show that this accidental gain, not the noise, decides finishing.

**Rule.** GDN head h updates as S_t = α_t S_{t−1}(I − β_t k kᵀ) + β_t v kᵀ.
1. Step 13's measurement (running, facts.md:33) gives, per plan and head, two regression slopes from one-write replays on exact state:
   - g_dec,h: the fraction of the decay (1−α) that survives rounding;
   - g_new,h: the fraction of the write β k(v − Sᵀk)ᵀ that survives.
2. Encode with pre-compensated coefficients:
   - 1 − α′_t = (1 − α_t) / g_dec,h, clipped so that α′_t ≥ 0;
   - β′_t = β_t / g_new,h, capped at 2β_t.
3. Re-measure the slopes under (α′, β′) and repeat once. The slopes depend on the coefficients because deadband is amplitude-dependent.

**Why it follows.** By Bussgang, the quantized transition equals C_h times the transition plus uncorrelated noise. Pre-dividing by C_h gives the exact model's expected transition. The noise is not scaled by a factor above 1 inside the loop, unlike trim.

**Cost.**
- Memory: 0 bytes per sequence; 2 × 768 fp16 constants in the kernel.
- Run time: about 2 scalar operations per head per token in the gate path, folded into the existing α and β computation. Tok/s must be reported against the unchanged codec (CHARTER.md:23, G-97).
- Rounding: unchanged (RSR), so this is not a reopening of the closed rounding line.
- GPU: the fit is about 5 min per 128 rows × 4,096 tokens per plan and iteration (facts.md:22). The test is one r48-sized arm per plan.

**Concrete case.** DB7 versus HX1017 in layers 7–10, 15 and 16:
- HX1017 forgets more there (facts.md:31). DB7's slow heads keep only about 3/4 of each decay, so 1 − α_eff ≈ 0.75(1 − α).
- The existing method leaves both as they are, and the gap is 13.5.
- With compensation, DB7's slow heads get 1 − α′ = (1 − α)/0.75 and recover the exact model's forgetting. HX1017's 2-bit heads get their over-forgetting removed.

**Predictions.**
- Compensated plans should fall in about [40, 47]: exact deployed is 43.8 and exact with exact gain is 47.0 (facts.md:27, question.md:9).
- DB7 should rise by about 6–13 points over 33.8.
- HX1017 may drop by up to about 3 points, because its edge over exact is gain-made (53.5 gain-only).
- Benchmark accuracy on the 634 items is unknown. Measure finishing first. The exact-state ceiling there is 92.4 against 89.6 for HX1017 (facts.md:6–7).

**What retires it.** The kill result of section 3, or the shuffled control matching it.

**Nearest published method, by what it decides.** 2610.15709 forces rounding one step toward the write's sign and adds a low-rank bypass (map.jsonl:528), which is the deadband patent's fix made per element. This idea leaves rounding and bytes unchanged and corrects the measured linear law in the transition coefficients instead.

It reopens no line of tried.md. Trim (code/gain191.py) scaled the stored state after rounding; this scales the coefficients before rounding, at the law measured by step 13.

**Needs the user:** set each head's forgetting to a target other than the exact model's. Exact state with HX1017's gain finishes 53.5 % against 47.0 % with the exact gain (question.md:9), so the exact law is not the best finishing law. This would let the codec change model behaviour, not only reduce error, which goes beyond G-97's "less error builds up" (CHARTER.md:22). The cheapest check that it is worth it is already in r48: the 53.5 versus 47.0 rows, rescored for accuracy on the 160 maths prompts.

Sources:
- [Bussgang theorem (Wikipedia)](https://en.wikipedia.org/wiki/Bussgang_theorem)
- [arXiv:1602.01139, Throughput analysis of massive MIMO uplink with low-resolution ADCs](https://arxiv.org/abs/1602.01139)
- [US4195350A, Method and apparatus for eliminating deadband in digital recursive filters](https://patents.google.com/patent/US4195350A/en)
- Search leads that I did not open: [Limit cycles in state-space structures for digital filters](https://digitalcommons.uri.edu/ele_facpubs/637), [Overflow oscillations in digital filters](https://www.nokia.com/bell-labs/publications-and-media/publications/overflow-oscillations-in-digital-filters/)
