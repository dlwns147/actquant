Facts read; searches done. Now I'm writing the 650-word proposal.

**1. Root cause**

At low width, the state codec forgets by magnitude. With a per-head scale Δ_h(b) set by the head's maximum, any stored component whose decayed size falls under half a step is rounded away at every write. D is computed from the stored M, so that content is never restored:

  retained(c, a) = c·ᾱ_hᵃ·𝟙[ᾱ_hᵃ|c| > Δ_h(b)/2], horizon A_h(b) = ln(2|c|/Δ_h(b)) / (−ln ᾱ_h).

A width therefore sets a horizon. Which task gains depends on what sits below that threshold:
- **Maths:** stale traces of earlier attempts and doubts, which keep re-checking going. Losing them closes the text (−2,069 tokens; 88 % right among ended).
- **Puzzles:** deduced placements, written once, small because many are superposed, and read thousands of tokens later. Losing them leads to false contradictions and wrong houses.

KV has no such threshold: its damage stays flat and its effects are small and of one sign. That is why the problem arises only for the state.

**Would refute it:** the fork with a subtractive dither at the same widths. Dither keeps the noise but removes the threshold (small means survive). If maths still gains ≥ +25 under dither, the cause is noise, not thresholded forgetting. The facts already lean my way: T −7.0, and no dither −2.5.

**2. Method: goal-horizon allocation**

- **Objective (from the goal):** J(π) = Σ_{t<W(π)} h_t(π)·p_t(π). Here π is a schedule (head, width, time), W(π) is its memory wall, h_t is the closing rate, and p_t is the chance the answer is right if closed at t. The p_t term makes it a "right answer before memory is gone" score, not a "does not end" score. The constraint is p_t(π) ≥ p_t(unlowered) on fact tasks.
- **Data (made tasks only):** generated arithmetic and word problems, and generated logic-grid puzzles with known answers. No benchmark items.
- **Where the signal comes from** (gradients failed because likelihood is blind, ≤.0001 nat):
  - (i) A state-level horizon map A_h(b). Inject a known key–value fact on a calibration text, then read its projection ⟨Ŝ_t − Ŝ_t^{¬fact}, vkᵀ⟩ against age at each width. This needs one deterministic pass per width, with no sampling noise.
  - (ii) Paired forks on made tasks with common random numbers, plus a forced-answer probe every 512 tokens. The probe gives p_t densely instead of one end-of-text bit; the fork showed the effect is ±40 points, so it has signal.
  - (iii) Head effects estimated over layer groups × widths with a random two-level design. Units are nearly additive, so a linear fit applies, and the effect is carried by few heads.
- **Runtime rule:** the task class is read from the prompt state (a classifier trained on made data; choosing by single text added nothing). For each class, pick the schedule maximising J under the budget. "Fact" heads keep A_h(b) ≥ the class's need horizon. "Loop" heads are cut at the class's best time, even before memory is full, because waiting is wrong when the cut helps. X's price then orders the rest.
- **By head or by text:** by head × class, with class chosen per text.
- **How the running head-split fork changes it:**
  - Gain and harm in different head sets: one schedule serves every class. Cut the gain heads early and protect the harm heads; no classifier is needed.
  - Same heads carry both: choice by class only, with a horizon per class.
  - Effect only appears when both sets are lowered (interaction): the additive design fails. Search whole schedules per class and keep (i) only as the parameterisation.

**3. Why it is ours**

- [RLKV, 2510.08525](https://arxiv.org/abs/2510.08525) picks KV heads with a reasoning reward. It has no recurrent state, no widths and no timing, and its reward is learned once rather than tied to a memory wall.
- [Quantized reasoning models think longer, 2606.00206](https://arxiv.org/abs/2606.00206) studies weights. Its fix is a logit penalty (a heuristic), and the length change it reports has the opposite sign to ours for the state.
- [Stuffed Mamba, 2410.07145](https://arxiv.org/abs/2410.07145) and the excluded kappa paper (2611.40077) get gains by adding forgetting through decay or training.

None of them treats bit width as a goal-priced, per-head horizon chosen during generation, or uses a cut that helps.

**4. Tests**

- **Cheapest (≤3 GPU-h):** one extra fork arm on the same 200 texts: the same last widths with subtractive dither (constants refitted).
  - **Kill:** maths gain ≥ +25 or puzzle loss ≥ −35 keeps the noise explanation and kills the threshold cause.
  - **My prediction:** maths +10, puzzles −15.
- **Second check (≈1 GPU-h):** the horizon map on 16 calibration texts. It must put more of HX1017's 2-bit heads than DB7's in the short-horizon "loop" set.
- **Accuracy test against X:** memory .50, 4K / 8K / 16K, 200 items × 2 seeds, schedules fitted only on made tasks. Paired difference with CIs, split by task, plus tokens to close.

**5. Expected gain over X at .50**

+3 / +5 / +4 points at 4K / 8K / 16K. Confidence: 30 %.

Where the numbers come from:
- Within the wall, a better choice of cuts wins 0 to 2 points.
- Earlier maths cuts move the wall through shorter correct texts. Later cuts cost maths −6.9 (.60 against .50); recovering half of that on the maths half of the items gives about +1.5 to 3.5.
- Protecting puzzle facts gives about +1 to 2. This is largest at 8K, where the .50 wall stops the most texts.

**Weakest point:** at .50 the budget may force fact heads to 2 bit anyway, so protection is not affordable. If so, the gain falls to the maths timing term only, about +1 to 2.

Sources:
- [RLKV 2510.08525](https://arxiv.org/abs/2510.08525)
- [2606.00206](https://arxiv.org/abs/2606.00206)
- [Stuffed Mamba 2410.07145](https://arxiv.org/abs/2410.07145)
- [Forget Faster, Think Shorter 2611.40077](https://arxiv.org/pdf/2611.40077)
- [DAMP 2608.27513](https://arxiv.org/pdf/2608.27513)
- [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169)
