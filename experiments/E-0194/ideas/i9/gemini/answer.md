### 1. Proposals

**Proposal A.** Strongest point: Directly answers 12-30 05:47 ("배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼"), extracting $1+832$ values per backward pass while grounding picks in measured whole-plan KL. Kills it: Omits formulas for combining anchors into a growing-KV queue, noise handling for heavy-tailed KL (3 tokens hold 37–92%), and GPU-hour cost; Guided-AP (`2610.27393`) and COMs (`2107.06882`) already cover residual-corrected gradients and pessimistic refitting, and straight-through derivatives may fail under low-bit scale feedback.

**Proposal B.** Strongest point: Adds the nonzero 1st-order teacher-KL cross-term $\nabla\mathrm{KL}(p_0\|p_{\pi})$ to X's 2nd-order Fisher term at intermediate allocations, capturing cross-unit amplification in one pass (~1.2–1.6 GPU-h). Kills it: Hand-set $S=4$ stages (0/25/50/75%) and $\max(0,\cdot)$ clipping break 12-28 ("휴리스틱은 좀 치우고"; no hand-set values) and bias noisy estimates upward; staged re-pricing is already in ScaleBITS (`2602.17698`) and GISP (`2510.18030`), which warn straight-through gradients fail at extreme low bits. Contradicts `facts.md` by claiming *every* non-gradient score lost (HG7 +3.5, A2 +8.2 beat DB7 at 7 MB).

**Proposal C.** Strongest point: Compares full continuations from checkpoint $z_j$ with paired confidence bounds, avoiding low-bit gradient bias and fitted-price optimizer's curse. Kills it: Choosing only between `{X, N}`—where `N` lost to `X` by +6.1% KL on gradual queues (step 243)—cannot find better head orders and mixes existing queues, breaking 12-28 ("기존 방법들을 섞는 거랑 별개로 기여점을 찾아야한다고"); full search cost is unknown, and rollout is Bertsekas (`Rollouts_Survey.pdf`).

**Proposal D.** Strongest point: Cleanly separates X's three late-collapse causes (sensitivity shift, lag, higher-order compounding) and replaces hand-set stages with order-change bisection and James–Stein shrinkage. Kills it: Omitting the nonzero 1st-order teacher-KL gradient $\nabla\mathrm{KL}(p_0\|p_a)$ (CoCurve `2607.17568` Lemma 1) leaves only X's 2nd-order self-term, missing cross-unit amplification; quantized-state re-pricing is already in ScaleBITS (`2602.17698`) and GISP (`2510.18030`), full bisection costs 16–32 GPU-h/cap, and it repeats B's false claim that all non-gradient scores lost.

### 2. What Survives

The strongest surviving disagreement is **why X collapses late and whether low-bit adjoints track it**:
- **Operating-point shift (B, A; D's 2nd-order subset):** At ~300–600 low-bit heads, sensitivity shifts, so re-taking $\nabla\mathrm{KL}(p_0\|p_a)$ (B/A) or 2nd-order Fisher (D) at reached allocation $a_{\text{mid}}$ beats X in predicting and lowering held-out KL.
- **Lag or broken straight-through gradients (C, A's doubt, `r3759` rival):** Either late collapse is lagged buildup from earlier cuts, or 3.2–3.5× scale feedback ruins low-bit straight-through gradients so adjoint-chosen cuts fail on held-out KL while direct whole-plan KL still ranks them.

**Cheapest separating test:** Read `r3759` (0 GPU-h) for lag vs. mispricing; then at one reached checkpoint $a_{\text{mid}}$, test B, D, and X against replayed KL on chosen and random next-release continuations (~2.4 GPU-h).

### 3. Next Step

Do not build D's 32 GPU-h loop or C's rollout yet. Run one **~2.4 GPU-h** test:
1. **Gate (0 GPU-h):** Read `r3759`. If halting cuts at $a_{\text{mid}}$ reproduces $\ge 80\%$ of X's late counter drop, kill re-pricing and target early-cut accumulation.
2. **One-point pricing (~1.6 GPU-h):** At $a_{\text{mid}}$ on X's `.50` schedule (50% of final state bytes freed), run `price271f.py` once on 32 calibration texts (2,048 tokens) to collect B's 1st-order $\langle g^{\text{KL}}(a_{\text{mid}}), \Delta y\rangle$ (unclipped and clipped) and D's 2nd-order Fisher term, applying **D's James–Stein shrinkage** (useful part of D).
3. **Held-out check (~0.8 GPU-h):** On 16–32 fresh calibration-type texts (2,048 tokens past last cut), measure paired forward KL to the clean W4 teacher from $a_{\text{mid}}$ to $F_{\text{end}}$ under X, D, and B (unclipped/clipped), using **A's chosen-vs-random one-release check** and **C's paired text-level CI** (useful parts of A and C).

**Kill rule & outcomes:** Kill adjoint re-pricing if `r3759` shows lag, OR if neither B nor D cuts held-out KL by **$\ge 3\%$** (95% paired CI upper bound $< 0.97$, step 275's bar) or beats X on chosen next-release cuts.
- Adjoints fail on chosen cuts while actual KL separates plans $\to$ pivot to A's measured-KL surrogate loop with X as control variate (Guided-AP) and COMs pessimism.
- B passes ($\ge 3\%$, CI $< 0.97$) and beats D $\to$ build a path-dependent adjoint queue using D's order-change bisection (replacing B's hand-set $S=4$) and A's measured-KL check, then evaluate on counters, MATH, and ZebraLogic.
- D passes and ties B $\to$ drop the 1st-order term and use D's 2nd-order refresh + shrinkage.
