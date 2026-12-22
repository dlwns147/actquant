# E-0187 i4, decision angle: gap, hypothesis and one conditional idea

## 1. Evidence

**Published (opened today, arXiv HTML):**
- [2611.12127](https://arxiv.org/html/2611.12127v1), Table 1: bf16 round-to-nearest (RTN) state lengthens reasoning on five of six hybrids. Qwen3.5-9B: length ×1.265, caps 118→223, accuracy 85.6→70.8.
- Same paper, Table 3: stochastic rounding (SR) at the same width removes 0.87–1.05 of the excess, read as "mostly rounding bias, not missing resolution".
- Same paper, §8 / Table 5: SR on the slowest heads, which carry the largest forced KL, removes nothing. It tests no width below FP16 and does not locate the extra tokens relative to the solution.
- [2610.15139](https://arxiv.org/html/2610.15139v2): on INT4 with the scale taken from the FP state, SR **adds** 6.71 nats. The gap is 0.62 at INT8. Models: Qwen3.5-0.8B/2B, Mamba-2.
- [2611.01864](https://arxiv.org/html/2611.01864v1), Prop. 3: RTN errors of successive writes have cross terms; under SR they vanish in expectation, but fresh errors are larger. Table 6 at INT6: SR helps hybrids (Qwen-3.5 0.0039→0.0016) and hurts Mamba-2 (0.0270→0.0352). Fig. 3a: loss rises with how often the state is re-quantised.
- [2609.39185](https://arxiv.org/pdf/2609.39185) (Weyl thresholds) was not opened in this session; I rely on our reading in `experiments/E-0175/results/probes/p1.md:7-9`.

**Ours:**
- `question.md:62` (step 6b): HX 4,517 vs exact 3,577 tokens to `</think>`. Later writes +1,422 [1,091, 1,743]; stored error −485; KV +3. Closed: HX 88.8 %, ST 99.6 %.
- `question.md:56` (6a): the excess is repeats of cells already right, not wrong facts.
- `question.md:50`: Q9 halves forced KL yet is no shorter (5,755 vs 5,590 tokens).
- `question.md:15`: Q9/HX read error is 0.94 at 2-bit heads.
- `question.md:55`: all heads at 8 bit gives 90.7 vs 83.8 accuracy.
- `tried.md:32`: plain SR and Weyl at HX widths lose 5–11 pp to quad, with replay error about 3× nearest.
- `E-0175/results/probes/p1.md:9-11`: our 2-bit grid is {−3,−1,1,3}·s with s fitted from the block max. Quad subtracts a per-(element, step) phase on read.

## 2. Question, then gap

The question in `question.md` (deferred commit vs width) is answered on our units: inconclusive leaning loss, with forced KL blind to the failure (`question.md:38,50`). I work from the question in `facts.md:29`: which property of arriving error keeps the search going.

Why it matters: each answer names a different write-rule target.
- Bias → unbiased rounding is enough, and quad already has it.
- Per-write size → only bytes help.
- Injection rate independent of what was written → the rounding decision is wrong at equal bytes.

**Gap (papers that disagree).** SR cures "thinks longer" at bf16 (2611.12127) but harms at INT4 (2610.15139) and is mixed at INT6 (2611.01864). No paper says which property of the arriving error drives length. Our unbiased 2-bit codec still leaves +939 tokens and +7.1 pp caps (`question.md:50,62`).

**Possible gain.** The upper bound for any write rule is the ST arm: −1,422 tokens, closed 99.6 vs 88.8 %. In accuracy the bound is at most exact minus HX = 8.6 pp (92.4 vs 83.8). Scorer noise: the 6b design has a CI half-width of about 320 tokens at about 2.5 GPU-h; 634 items give about ±2.4 pp.

## 3. Hypothesis

**H-INNOV.** Length is driven by the innovation rate: the variance each write injects into every stored element, whether or not that element received content.

- A bf16 float grid is fixed. SR there moves an element with probability p equal to its true movement in grid steps, so innovation is Δ²p(1−p), near zero for an idle element.
- Our codec refits s and re-draws the phase at every write. Every element is re-rolled, at (2s)²/12 = s²/3 per step under quad. Plain SR on a moving grid gives a mean of 2s²/3; `tried.md:47` records the s²/3 figure and `p1.md:33` predicted the doubling.
- An item written at τ and read n tokens later carries n·s²/3·‖k‖² of noise unrelated to it. Marks such as "cell checked" expire, and the model re-checks (the 6a repeats).
- Standing error (ST) does not grow, so later marks stay legible.
- This reconciles the three papers: SR helps where the grid is static and hurts where it moves.
- Q9 re-rolls less often but 5.9× larger at each commit (`question.md:15`), so it is not expected to be shorter.

That the grid actually moves at most writes is my inference from `p1.md:9-11`; M0 below checks it.

**Strongest rival, H-READ.** Instantaneous noise at decision tokens (the read-error size) sets the choice to re-check. State memory plays no role.

**Second rival, H-BIAS.** Swallowed small writes, as in 2611.12127.

**Cheapest tests:**
- **CPU, existing texts (6a parser).** Measure the hazard of re-stating a correct cell as a function of tokens since its last statement, HX vs exact. H-INNOV predicts the HX/exact hazard ratio rises with age. H-READ predicts a flat ratio. A flat ratio kills mine.
- **GPU, 6b design, about 2.5 GPU-h.** Start from the ST state with exact writes plus injected error:
  - N1: fresh read-only noise of HX one-step size, not stored.
  - N2: constant offset of HX stationary size.
  - N3: stored innovations at HX rate.
  - N4: deadband swallowing, no noise.
  - Mine predicts N3 ≈ HX and N1 ≈ N2 ≈ ST.
  - Kill: N1 reproduces at least half of +1,422, or the CI of N3 − ST includes 0. N4 large supports H-BIAS.

## 4. Idea (conditional on the CPU test or N3): minimum-innovation unbiased write

**Decision taken wrongly.** Quad chooses, per element and step, the level nearest to y + fresh phase on a refitted grid. That minimises one-step error and ignores the change relative to what was stored.

**Right criterion.** Minimise E‖Ŝ_t − Ŝ_{t−1} − (true update)‖² subject to E[Ŝ_t | Ŝ_{t−1}] = aŜ_{t−1} + w. The constraint is the no-swallowing condition.

**Solution per element.** Hold the grid and move the previous code by ⌊δ + u⌋, where δ is the update in level spacings and u is an iid hash. Variance is (2s)²p(1−p), the minimum for an unbiased integer move.

**Holding the grid.** s comes from a power-of-two ladder and changes only when the block max leaves [s_max/2, s_max]. Only then is the block re-rolled.

**Cost.** Stores are unchanged: the ladder exponent sits in the existing scale field, so bytes are equal. Run time is one hash instead of quad's two and a plain decode. The step is up to 2× coarser than a fitted scale.

**Concrete case** (2-bit slow head, a = 0.999, y = 1, no write on the row): δ = −0.0005.
- Quad re-rolls: innovation s²/3.
- Mine moves one level with probability 0.0005: innovation 0.002 s², 167× less, same expectation.
- It beats quad element-wise whenever p < 0.092; above that it is up to 3× worse.

**Prediction.** Unknown. Measure first:
- **M0, replay on `out/rec`** (13 s per history, `question.md:19`): the share of (element, step) pairs with p < 0.092 on a held grid, and the share of steps where the ladder scale changes.
- **Then the 6b arm.** The incumbent is HX at 4,517 tokens; the bound is ST at about 3,095.

**Retire if** M0 gives a mean innovation at or above s²/3, or the 6b excess over ST is not cut by at least half.

**Controls if my cause is wrong:**
- Quad on the same held ladder isolates grid holding from re-rolling.
- RTN on the held grid has zero innovation but is biased.

**Nearest published.** SR and Weyl (2611.01864, 2609.39185) decide the rounding threshold on a grid refitted each step. This rule decides to keep the grid and the previous code, so the injected change is proportional to the true movement.

**Repeats `tried.md:10,32`** (plain SR, fixed dither). Different now: those ran on the per-step fitted scale, where every element re-rolls, and fixed dither was deterministic and so swallowed small writes. Whether that scale really moved at most steps is M0's first output; if it did not, this idea is the same method and is dropped.
