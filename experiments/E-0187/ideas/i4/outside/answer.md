# E-0187 · arriving state error: increments lost vs old content re-rounded

**The quantity every attempt chooses (closed to me):** how many bits each GDN state head gets, plus the rounding rule applied when the whole state is re-encoded at each step. Still open (CHARTER.md:22-23, G-97): which information gets re-rounded, and when, at equal bytes.

## 1. Evidence

**Our records**
- 6b (question.md:62, facts.md:21-23): the text is forced up to the solved grid, then decoding runs free.
  - HX takes 4,517 tokens to `</think>`, exact takes 3,577.
  - Making the later writes exact (ST) cuts −1,422 [−1,091, −1,743] tokens and raises closure from 88.8 % to 99.6 %.
  - Error already stored at the boundary shortens the text (−485). KV history adds nothing (+3).
- Q9 halves forced KL but barely changes the 2-bit heads (error ratio 0.94; 3-bit 0.66, 4-bit 0.46). It is not shorter and caps more (question.md:15, :50).
- Making the 2-bit heads exact and making the wide heads exact push the closing probability in opposite directions (question.md:43).
- Setting all heads to 8 bit recovers most of the gap: 90.7 vs exact 92.4 (question.md:55).
- The extra text repeats cells that are already right: +46 per text, 2/3 of it after the grid is right (facts.md:20).

**Outside sources**
- *Numerical analysis.* Croci et al., [Stochastic rounding review](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/), describes "stagnation": tiny updates smaller than half the spacing between representable numbers are lost, so "the information in the updates is lost" (§6.1). In their ODE/PDE tests, "the RN solution always stagnates close to the initial condition, while SR successfully captures the correct steady-state solution" (§8.5).
- *Digital signal processing.* The [deadband patent US4195350](https://patents.google.com/patent/US4195350) describes a recursive filter that rounds its own register every cycle. Small differences become "literally undetectable", so the register cannot "be changed to some new value".
- *Prior work on recurrent-state quantization.*
  - [arXiv 2610.15139](https://arxiv.org/abs/2610.15139): "a quantizer applied at each step sits inside the recurrence and its errors compound".
  - [arXiv 2611.01864](https://arxiv.org/abs/2611.01864) (LoReS): stochastic rounding "to limit error accumulation under repeated requantization".
  - In both, the whole state is re-quantized at every step. Neither separates two sources of error: rounding of the new increment, and re-rounding of old content that only decayed or was partly erased.

## 2. Question, then gap

Each HX step re-encodes Q(α·S·(I−βkkᵀ) + βvkᵀ). The error that keeps arriving therefore has two sources:
- **(A) the increment is under-recorded.** Stagnation or deadband, or with quad dither a low signal-to-noise ratio of the write against that step's noise.
- **(B) old content is churned.** Every element gets fresh rounding noise every step, even when no new information arrives: the readout of facts already stored keeps moving.

**What the project would do under each answer:**
- Under A, the target of the cost or codec is how well the write is kept along the read directions.
- Under B, the codec should stop re-rounding content that did not change.
- Under "size on 2-bit heads only", neither applies. Note that Q9 never tested this, since 2-bit heads were 0.94 under Q9.

The question in question.md asks whether deferral beats width. It cannot separate A from B: Q9 both defers the content re-rounding and sums nine increments before rounding them.

**Gap.** Of the error that keeps arriving, which part lengthens the text — lost increments or churned content — is unresolved. Nothing on record or in print separates them.
- **Upper bound on the gain:** the HX−ST difference of 1,422 tokens (6b). In free generation, exact minus HX is +8.6 pp accuracy and −7.1 pp caps (question.md:50).
- **Noise of the cheapest scorer:** the 6b 95 % CI half-width is about ±330 tokens on 240 rows (80 items × 3 seeds). Splits of about 25 % of the effect or more can therefore be resolved.

## 3. Hypothesis

**Best supported: B, content churn.** Rounding noise that arrives every step on elements that received no new information makes the readout of stored facts (the cells already verified) move. The model then re-checks them.
- Fits ST: with exact updates, no churn.
- Fits the fact that error stored at the boundary is harmless: it is a fixed offset, not a moving one.

**Strongest rival: A, increment under-recording.** The record "this cell was checked" is never written cleanly, so it is redone.
- Fits Q9: summing nine sub-step-size increments on 2-bit heads still falls below the 2-bit step, hence 0.94.

**Cheapest test, in two stages**

1. **CPU, on existing data.** Use the recorded per-head inputs and boundary states (out/rec, out/replay; r25–r31). For each write t and head h, take P_U, the projection onto the rank-8 read subspace (E-0185), and split the step error of HX:
   - e_inc = [Q(T(S)+w) − Q(T(S))] − w
   - e_con = Q(T(S)) − T(S)

   Report ‖P_U e_inc‖² and ‖P_U e_con‖² by width, together with the fraction of elements that get a non-zero increment.

2. **GPU, the 6b harness unchanged** (80 items × 3 seeds, forced to the solved grid), with two simulated arms after the boundary:
   - **CON:** S_t = Q(T(S_{t−1})) + w_t (content re-rounded, increment exact).
   - **INC:** S_t = T(S_{t−1}) + [Q(T(S_{t−1})+w_t) − Q(T(S_{t−1}))] (exact content, increment kept only as far as HX's codec keeps it).

   Cost is about that of 6b (4 L40S jobs of about 25 min).

**Kill condition for B:** CON lengthens by less than 1/3 of HX−ST (under about 470 tokens) while INC lengthens by 2/3 or more.

## 4. Idea

The gain is measured as an upper bound. Whether B holds is not yet tested, so the idea below goes ahead only if CON reproduces at least half of HX−ST.

**Name: Lazy-decay integer state (decay held in the scale; only increments are rounded).**

**Decision the incumbent gets wrong.** HX re-encodes every element every step. An element whose new write is about zero still receives fresh error that is uniform on ±Δ/2 under quad dither, with variance Δ²/12 per step. Here Δ is the quantization step.

**Rule**
- Store integer codes C, plus one fp32 scalar per head, c_t = ∏α. Decay only multiplies c_t, so the codes are never re-rounded because of it.
- Each step, compute u_t = β(v − Ŝk)kᵀ / (c_t·Δ) in fp32 from the dequantized state Ŝ.
- Update C ← C + SR(u_t), where SR is stochastic rounding using the existing hash.
- An element with u ≈ 0 then gets error ≈ 0: its error variance is Δ²·p(1−p) with p = |u|. Under HX it gets Δ²/12.
- Re-encode a head in full only when c_t has halved or a code saturates. For α ≈ 0.99 that is about once per 70 steps.

**Concrete case.** A cell that is already right and is not rewritten during the post-grid stretch, which is 2/3 of the excess (facts.md:20):
- HX gives it about 1,000 fresh draws of noise with variance Δ²/12.
- This rule gives it none until the next re-encode.

The distribution of p comes out of stage 1. If p is close to 0.5 almost everywhere, because the erase term is dense, the two rules converge and the idea is dropped.

**Cost**
- Bytes: 3,072 B of scale per sequence (768 heads × 4 B), funded from the PW queue as Q9 was (r9: equal bytes).
- Run time: an add plus SR per element instead of a full encode. The encode dominates the state kernel (r3: skipping it gave −47 %).
- tok/s must be measured on the packed engine next to HX (G-97).

**Predicted score**
- 6b length ≈ 4,517 − f × 1,422, where f is the CON share from stage 2. f is unknown.
- Free-generation accuracy: unknown. Incumbent HX: 83.8 (question.md:50).

**Retired if:** in the 6b design, the arm is not at least 470 tokens shorter than HX at equal bytes.

**Simplest control.** Keep the lazy-decay scale but keep re-encoding the whole state with quad dither. If that alone gives the same gain, the cause is how decay and scale are handled (the 2610.15139 line), not churn.

**Nearest published method:** [LoReS, 2611.01864](https://arxiv.org/abs/2611.01864). It applies SR to the whole state at each re-quantization. This rule rounds only the increment and never re-rounds content because of decay.

**Repeats from tried.md**
- **tried.md:49** ("deferred old-state transformation", not run). What is new: 6b now shows that the error arriving after the solved grid, not the error already stored, sets the length. The rule also never re-rounds for decay, rather than deferring it.
- **E-0175** (tried.md:32; plain SR rejected). There, SR re-rounded the whole state every step, so its noise fell on all content.
