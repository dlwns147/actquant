# Proposal A

# Lead's own answer to round i7 (12-30 05:5x), written after reading the three
Agreed by all three: (i) measured one-unit KL and fits to random joint cuts lose by the optimiser's curse: the queue picks what the noisy price underprices; the adjoint wins by variance, not by seeing more; (ii) X's own open loss is that every price is taken with all other units exact.
The user's direction (05:46): the score of a WHOLE plan works (Spearman .905 against .05), so learn a predictor of it and search with it, as actquant does. My record shows the loop was never run: one fit on random cuts, one refit.
Why the two belong together. A whole-plan KL gives one number a run; 832 units need hundreds of runs. But a backward pass AT an evaluated plan a gives D(a) and the derivative of D for every unit at once: 1 + 832 numbers. At the exact plan that derivative is zero (KL at its minimum), so X must use the Fisher term only; at a lowered plan it is not zero and carries the cross terms with every unit already lowered.
Proposal G (gradient-enhanced predictor along the path): the predictor D^(a) is anchored at plans a_1 .. a_K the search itself has reached; near a_k: D(a_k) measured + sum over changed units of [first-order KL derivative x real codec difference on the trajectory at a_k + X's second-order term at a_k]; the search rebuilds the queue with it, the new picks are MEASURED (value and derivative on fresh calibration texts), added, repeated until the measured summed KL of the path stops falling. Measured values correct the curse; derivatives give the dimension; no grouping, no labels, nothing at runtime.
Cheapest test: at one plan X reaches at .50 (a_mid), does [measured KL + derivative] predict the KL of plans one release further, chosen AND random, better than X's exact-base price, on texts not used? Dead if not better on the chosen ones.
What I doubt: a straight-through derivative through 4-bit writes may be useless when the scale feeds back; KL's value term may be ruled by three tokens; r3759 may say the late loss is lag, not price.


# Proposal B

### 1. Why Every Non-Gradient Score Lost to X (and Competing Accounts)

**One supported reason: selection bias (winner’s curse) from low signal-to-noise ratio when pricing 832 units without an adjoint.**
A greedy min-price-per-byte queue over 768 state heads and 64 KV heads actively selects units whose damage is *underestimated*. Direct single-unit JSD/KL fails this regime because 3 tokens carry 37–92% of a text’s recall KL and single-head effects sit near numerical noise (E-0174: $\sim 10^{-5}$). Joint-cut KL regression (steps 236b/240b/243) trades this for colinearity/fit noise, so the queue picks underpriced units (+6.1% [4.8, 7.6] KL on gradual queues). Write-only metrics (G-0165) omit output sensitivity; whole-text metrics cannot price single units. By contrast, X’s adjoint computes all 832 sensitivities in one backward pass with zero finite-difference or regression noise, contracted with each head’s exact accumulated write error.

**Competing explanation (horizon/dynamics):** Non-gradient scores lost not from SNR, but because short windows (512 tokens, E-0118/E-0128) missed post-cut error buildup (25.8 to 66.0 m nats per 512 tokens).

**Refuting fact:** Compute variance-reduced, fp32-compute single-head KL on the same 32 calibration texts and 2,048-token horizon as X across two disjoint 32-text splits. If split-to-split rank correlation on the 200 cheapest units is $\ge 0.95$ (matching X’s SNR) *and* its queue still loses to X on held-out KL, SNR/winner’s curse is refuted.

**Still unexplained / reframing:** The right question is not how to avoid gradients, but how to fix X’s **exact-base failure**: when 623 state heads reach 2 bit on interleaved counters, X drops from 51% to 33%, and further cuts priced 0.1–7 m nats crash it to 5%. Two causes compete—(a) **operating-point shift** (exact-base prices break under 3.2–3.5× scale drift and 600+ low-bit heads) vs. (b) **lagged buildup** from earlier cuts. Pending run `r3759` settles (a) vs. (b).

---

### 2. Score and Search: Staged Path-Dependent Adjoint Queue (SPAQ)

At the unquantized base $\pi^{(0)}$, $p_{\pi^{(0)}} = p_0$, so $\nabla \mathrm{KL}(p_0 \| p_{\pi^{(0)}}) = 0$; X must use a zero-interaction 2nd-order Fisher term. Once the queue reaches a lowered allocation $\pi^{(s)}$, $p_{\pi^{(s)}} \neq p_0$, so the exact 1st-order teacher-KL adjoint becomes nonzero and captures cross-unit error amplification across all 832 units in **one backward pass** (keeping the adjoint’s SNR).

**Units & menu:** 768 state heads $w \in \{8,6,4,3,2\}$ (start 8, PW on all); 64 KV heads ($8 \text{ layers} \times 4 \text{ heads} \times \{K,V\}$), $w \in \{4,3,2\}$ (start 4). Exact packed byte deltas: constant $\Delta B_u(w \to w')$ for state; $\Delta B_u(w \to w', T) = \Delta b_u(w \to w') \cdot T$ for KV (128-token exact window).

**Score at stage allocation $\pi^{(s)}$:** On X’s $N=32$ calibration texts and $H=2,048$-token decode window (clean FP-state/4-bit-KV teacher logits $p_0$ cached once), run one forward+backward pass under $\pi^{(s)}$ to obtain:
- $g^{\mathrm{KL}}_{u,n,t}(\pi^{(s)}) = \nabla_{y_{u,n,t}} \mathrm{KL}\!\left(p_0(\cdot|x_{<t}) \,\|\, p_{\pi^{(s)}}(\cdot|x_{<t})\right)$,
- $g^{\log}_{u,n,t}(\pi^{(s)}) = \nabla_{y_{u,n,t}} \log p_{\pi^{(s)}}(x_t | x_{<t})$,

where $y_{u,n,t}$ is unit $u$’s readout. Replay unit $u$’s codec from current width $w_u = \pi^{(s)}_u$ to $w' < w_u$ on the inputs recorded *under $\pi^{(s)}$* to get the real perturbation $\Delta y_{u,n,t}(w_u \to w' \mid \pi^{(s)})$. Define the per-token incremental KL price:
$$P_u(w_u \to w' \mid \pi^{(s)}) = \max\!\left(0,\; \frac{1}{NH}\sum_{n=1}^N\sum_{t=1}^H \left\langle g^{\mathrm{KL}}_{u,n,t}(\pi^{(s)}),\; \Delta y_{u,n,t}(w_u \to w' \mid \pi^{(s)}) \right\rangle\right) + \frac{1}{2}\max\!\left(\bar{I}_u(\pi^{(s)}),\; \bar{S}_u^2(\pi^{(s)})\right)$$
where $\bar{I}_u, \bar{S}_u^2$ are X’s exact 2nd-order terms evaluated with $g^{\log}(\pi^{(s)})$ and $\Delta y(\cdot \mid \pi^{(s)})$.

**Noise handling:** (1) Simultaneous adjoints eliminate finite-difference/fit winner’s curse; (2) $\max(0, \cdot)$ on the 1st-order term forbids chasing text-specific negative-KL cancellation noise while pricing systematic amplification; (3) $\max(\bar{I}_u, \bar{S}_u^2)/2$ matches X without added constants.

**Search & queue:** Partition total cuts from $\pi^{(0)}$ to all-lowest into $S=4$ equal stages (0%, 25%, 50%, 75% of cuts; $S=1$ recovers X). Within stage $s$, whenever memory fills at token $T$, apply:
$$(u^*, w'^*) = \arg\min_{u,\, w' < w_u} \frac{P_u(w_u \to w' \mid \pi^{(s)})}{\Delta B_u(w_u \to w', T)}$$
(over each unit’s lower convex hull). At each stage boundary, freeze $\pi^{(s+1)}$, recompute $P_u(\cdot \mid \pi^{(s+1)})$, and continue. The resulting schedule $\{(T_k, u_k, w'_k)\}$ is precomputed offline: zero runtime overhead over X.

**Cost:** $S=4$ pricing passes using `price271f.py` ($\approx 0.3\text{–}0.4$ GPU-h/pass) $\approx \mathbf{1.2\text{–}1.6}$ **GPU-h**.

---

### 3. Cheapest Decisive Test (< 3 GPU-h), Kill Criterion, and Forecast

First read `r3759` (0 GPU-h): if lagged damage explains all late collapse, SPAQ cannot fix that mechanism. Otherwise, at cap `.50` (4K/8K target, 128-token window):
1. Compute SPAQ ($S=4$) and ablation SPAQ-2nd ($S=4$, omitting the 1st-order $\nabla\mathrm{KL}$ term) on the 32 calibration texts (~1.5 GPU-h).
2. Measure held-out teacher-forced $\mathrm{KL}(p_0 \| p_{\pi(T)})$ on 32 disjoint texts at tokens 2K, 4K, 5K, and 6,285 for X, SPAQ, and SPAQ-2nd (~1.0 GPU-h; total **~2.5 GPU-h**).

**Kill criterion:** Kill if at token 5K–6.285K SPAQ reduces held-out KL by **< 10%** vs. X (or 95% paired CI includes 0), or if 75%-stage prices have Spearman $\rho \ge 0.95$ with X’s exact-base prices.
**Forecast:** Unknown; measure the 50%/75% rank shift and `r3759` first (E-0144/step 275 tested KV-only shifts, never 600+ low-bit state heads).

---

### 4. Nearest Published Work and Record Check

- **GGA+PW (`arXiv:2610.39931`):** Static exact-base gradient + DP for state only; lacks dynamic KV+state queue, path-dependent re-pricing, and $\nabla\mathrm{KL}$ cross-term.
- **PM-KVQ (`2505.18610`), Downshift (`2612.18060`), Geodesia-KV (`2608.23599`):** Progressive KV only, static sensitivity order.
- **Joint KV+state (`2611.38968`):** Uniform static grid + 16-bit residual; no per-head dynamic lowering.
- **CASA (`2609.25916`) & IMPQ:** Cross-layer interaction search for static weights; not a growing-token adjoint queue for state+KV.

**Quote conflict noted:** `question.md` allows pricing at a lowered allocation, whereas `user_words.md` G-57 rejects an *all-2-bit* base ("already too damaged"). SPAQ obeys G-57 by starting at $\pi^{(0)}$, re-pricing only at intermediate trajectory states $\pi^{(s)}$, and always differentiating KL against the clean teacher $p_0$. Also, `user_words.md` (G-87; 12-26 18:4x) supersedes CHARTER §3’s earlier ban on KL/JSD objectives.

Requirements:
- 2026-12-24 02:20 & 2026-12-27 17:48: Joint dynamic gradual lowering of state and KV as tokens grow; met by SPAQ’s unified per-byte queue over state and KV heads.
- 2026-12-26 02:41, 03:20, 18:4x & G-87: Keep gradient where it works, fix where it fails, keep KL/JSD open (supersedes CHARTER §3); met by combining teacher-KL 1st-order adjoint with 2nd-order Fisher at $\pi^{(s)}$.
- G-57 (2026-12-17 13:1x): Never price from an all-2-bit collapsed base (constrains `question.md`); met by staged trajectory checkpoints $\pi^{(s)}$ referenced to clean teacher $p_0$.
- G-62 (2026-12-17 18:3x) & 2026-12-27 19:33/19:35: No grouping, per-head state and KV units; met (768 state + 64 KV units).
- 2026-12-29 23:41: No token positions or KV blocks; met.
- G-89 (2026-12-18 20:5x) & 2026-12-28 21:44: No benchmark labels/accuracy in score; met (calibration texts only).
- 2026-12-30 05:43: No key-row pruning; met.
- 2026-12-27 02:4x/03:23 & 2026-12-28 08:19/08:28/08:57: State 8/6/4/3/2 with PW (start 8), KV 4/3/2 (start 4), no added forgetting, no hand-set heuristics; met.
- 2026-12-26 20:31 & 2026-12-28 08:5x/15:50: Contribution must remove a measured loss of X rather than mix published parts; met by targeting X’s late low-bit exact-base collapse.


# Proposal C

## 1. Why the alternatives lost

**My leading explanation is selection bias in estimating the marginal damage of a cut.** The allocator repeatedly selects the most underestimated costs among hundreds of alternatives. Accuracy on typical allocations therefore says little about accuracy on the allocations the score itself produces.

The strongest evidence is the sequence of experiments:

- Step 235: directly replayed KL ranked eight unseen head sets by answer damage at Spearman .905, versus .05 for X.
- Step 236a: prices fitted to joint interventions predicted unseen sets at .914.
- Step 236b: optimizing those prices produced **339%, 297%, and 68% more KL** at 2, 4 and 6 MB.
- Step 243: actual gradual queues remained 6.1% worse.

This is a reversal between prediction and optimization. Three tokens carrying 37–92% of recall KL make such selection particularly dangerous. X gets substantial statistical sharing from the backward pass.

This explanation is provisional. One-head JSD winning JSD while losing answers also admits objective mismatch. The evidence does not establish one universal cause.

**Refutation:** on independent calibration texts, compare predicted versus realized damage differences for the cuts selected by each estimator and for uniformly sampled legal alternatives at the same allocation. If selected alternatives show no additional optimistic error relative to X, selection bias cannot explain the loss. If replay improves KL but still loses content, objective mismatch survives.

The late counter collapse alone does not establish mispricing. Damage from earlier cuts may still be accumulating. Read r3759 before attributing it to the last cuts.

## 2. Proposed score and search

**Use paired continuation damage to choose between competing joint queues.** Retain X and the existing refitted N as proposal generators. N's isolated success at severe compression supplies a specific reason to test its decisions there. Discard its fitted prices as estimates of realized damage.

For calibration text \(i\), let \(p^0_{it}\) be the unlowered W4 model's distribution with state 8+PW and KV4. Let \(z_j\) contain the actual stored codes, scales, PW contents, widths and occupied bytes immediately before memory release \(j\).

For each proposal \(a\in\{X,N\}\), apply its existing per-head queue until the next write fits:

\[
u=\arg\min_{u\text{ legal}}
\frac{C^a_u(w')-C^a_u(w)}
{B_u(w,t)-B_u(w',t)}.
\]

Use actual packed byte differences, recomputed as KV grows. Keep X's KV prices for any coordinate N lacks. Preserve the existing codec and corrections.

Complete each proposed continuation with its own queue through the common achievable horizon \(T\), determined by the cap, minimum widths and requested generation limit. Force identical calibration tokens throughout.

\[
L_i(a\mid z_j)=
\sum_{t=j}^{T}D_{\rm KL}
(p^0_{it}\Vert p^{a,z_j}_{it}).
\]

Here \(j\) in the sum denotes the token of release. Score the **difference** between complete continuations, including subsequent irreversible cuts. A KV cut that delays several state cuts consequently receives credit for the recurrent errors avoided during that interval.

Maintain the best previously simulated feasible continuation as incumbent. At each release compare it with both proposals, using cached identical continuations. Replace it only when the paired upper confidence bound on mean excess damage is negative. Use independent texts as sampling units, paired resampling, and simultaneous 95% bounds across the finite release comparisons. Otherwise retain the incumbent. Commit only the current release and repeat offline. Deploy the resulting schedule without replay.

This is conservative policy improvement. With exact expectations, retaining the incumbent guarantees nonincreasing continuation loss at every replacement, by induction. Finite calibration and adaptive reuse remove that population guarantee. An untouched test set is essential.

## 3. Cheapest decisive test

First test **one release**, the first at which N and X disagree after X starts sending state heads to 2 bits, on the recorded .50 counter schedule. Fork the identical stored checkpoint. Compare X throughout, N throughout from that checkpoint, and N for this release followed by X. The third arm isolates the immediate decision from the continuation policy.

Use 32 calibration and 40 fresh held-out texts, matching existing studies. Freeze the choice before opening held-out results. Measure summed forward KL through the common wall and report paired text-level intervals. Also inspect whether the selected reversal replicates across calibration halves.

At the recorded 967 tokens/s, four full 6,285-token passes over 72 texts cost approximately **0.52 GPU-hours** before logit and checkpoint overhead. Time one item first. The full offline search costs approximately

\[
\frac{32\sum_j k_j(T-t_j+1)}{3600r}
\]

GPU-hours, with \(k_j\le2\) new continuations and measured replay throughput \(r\). Its actual cost is unknown.

Use step 275's existing 3% improvement threshold. Advance if the held-out upper confidence bound for the damage ratio is below .97. Kill this intervention if the lower bound exceeds .97. Otherwise unresolved. Forecast unknown. A KL win still requires subsequent content and benchmark validation.

## 4. Prior work and remaining claim

[GGA+PW](https://arxiv.org/abs/2610.39931) supplies gradient allocation and recent writes. [PM-KVQ](https://arxiv.org/abs/2505.18610) supplies progressive KV lowering. [Joint KV/state quantization](https://arxiv.org/abs/2611.38968) studies their shared budget. [MixQuant](https://arxiv.org/abs/2607.23047) already addresses configuration-dependent sensitivity. [Bertsekas's rollout method](https://www.mit.edu/~dimitrib/Rollouts_Survey.pdf) already supplies the search principle.

The remaining testable claim is that comparing feasible continuations from the actual recurrent memory avoids selection errors large enough to improve X under growing KV occupancy. Neither novelty nor improvement is established.

Requirements:

- G-35, “gradient 가 왜 더 잘되는지 원인” — identifies a falsifiable cause.
- G-47, “grdient, jsd 둘다 고려해봐” — considers both families and their measured reversals.
- G-57, “2비트 기준 모델을 쓰지말라니까?” — retains the unlowered reference. Lowered memory is the intervention checkpoint.
- G-85, “예측이 잘되는지를 확인” — tests predictions on independent texts.
- 12-24 02:20, “정해진 메모리에서 … 동적으로 최적으로 줄이는” — irreversible joint releases under one cap.
- 12-26 03:20, “기울기 점수 자체를 이긴다가 목표가 아니라” — overrides any requirement to abandon gradients.
- 12-26 02:44, “출력을 끝내지 못한다 자체로 … 휴리스틱” — no termination score.
- 12-27 02:4x, “8비트 pw를 상한으로” — state 8/6/4/3/2 with PW.
- 12-27 03:23, “kv 탐색공간은 2 3 4” — KV starts at four.
- 12-27 19:35, “kv 는 헤드단위로 안하나?” — separate head-level K and V decisions.
- 12-28 07:49, “더 낮출수 없으면 끝내야” — common physical stopping wall.
- 12-28 21:44, “정답률을 직접 사용하는방법이잖아” — label-free selection.
- 12-29 23:41, “토큰 단위는 지금 … 아니라니까” — no position-dependent allocation.
- 12-30 05:43, “그냥 pruning으로 느껴지는데” — retain every head and row.


# Proposal D

## 1. Why every non-gradient score lost

**The one reason:** every non-gradient score measured each unit's damage directly, and that quantity is heavy-tailed. The queue then picks units on the noise in that measurement. Three tokens hold 37–92 % of a text's recall KL. A greedy queue or DP takes the units whose damage happened to be measured too low (the optimizer's curse):

- Item 2 of the facts says it outright: "the queue picks what the fit prices too low".
- Item 1: JSD plans came out better in JSD but worse in answers.

The gradient price wins because it is an average of a smooth linear quantity, using the codec's real write error over every write and token. Its spread between units is far larger than its noise: rival gradient prices agree at rank .97–.99. It does not win because it sees more.

**What refutes this:** cut the calibration texts into two disjoint halves and price every unit on each half. If direct one-unit JSD prices rank units as consistently between halves as the gradient prices do, and their plans still lose in answers at equal bytes, the reason is wrong. The rival would then hold: damage on fixed text is simply not answer damage. Item 1's "better in JSD" leans toward that rival if it was a fresh, independent held-out measurement.

**X's remaining loss is a different problem: where the price is taken.** Every score so far, the gradient included, is taken with all other units exact. In the last ten blocks X ends with 623 heads at 2 bit:
- X's own plan is priced at 46 m nats a token.
- Another plan at the same bytes is priced at 3.9 m nats, yet measures nearly the same (39 % right against X's 33 %, as the facts give them).
- Further cuts priced at 0.1–7 m nats take X from 33 % to 19, 12, 7 and 5 %.

Three explanations compete, each with its own prediction:
- **A. Sensitivity moves.** The gradient through the model changes once most heads are at 2 bit. Prediction: the same cuts, re-priced at the allocation X has reached, cost several times their exact-base price.
- **B. X's own earlier cuts keep growing.** Damage builds to its late rate only over about 2,048 tokens. Prediction: the re-priced cost stays at its exact-base value, yet quality keeps falling even if no further cut is made.
- **C. Errors compound beyond first order.** Prediction: the re-priced gradient stays the same, but measured damage is larger than the sum of single-unit damages.

Run r3759, which decides between A and B, has not finished: its log shows only START. The open cause is therefore A vs B vs C, and step 3 below settles it.

## 2. Proposal: the gradient re-taken at the allocation the queue has reached

This keeps the gradient's low variance and moves only the point where it is taken.

**Notation**
- Allocation a = (w_u) over 768 state heads and 64 KV units (each KV head's K or V).
- The 32 calibration texts (X's own) are teacher-forced while the model runs with states and KV stored at allocation a.
- The cut being priced is unit u going from w_u to the next lower width w_u⁻.

**What is measured, per text**
- Codec difference at write s: δ_{u,s}(a) = q_{w⁻}(S_{u,s}) − q_{w_u}(S_{u,s}), the real codec with the b, c correction, on the trajectory under a.
- Gradient: g_{t,u,s}(a) = ∂ log p(x_t | x_<t; a) / ∂S_{u,s}, straight-through the codec and back through the recurrence.
- First-order effect on token t: e_t = Σ_{s∈[t−H,t)} ⟨g_{t,u,s}(a), δ_{u,s}(a)⟩, with H = 2,048. H is X's horizon, where 4-bit damage reaches its late rate.
- Price: p_u(a) = max(mean I, mean S²)/2, computed from e_t exactly as X does. The functional is unchanged; only the point a is new.
- Score for the queue: p_u(a)/β_u, where β_u is freed bytes. For KV, β_u is bytes per token times the current length.

**Path and when to re-price** (no constant set by hand)
1. Start at a₀ = 8-bit state with PW and 4-bit KV.
2. Run X's queue offline on the calibration texts at cap ratio ρ up to the target length. This gives the allocation as a function of freed bytes F, a(F).
3. Re-price at the end of the path. If the order of the next cuts changes, bisect the path and re-price at the midpoint. Keep bisecting each segment until its order is stable.
4. Rebuild the path with the new prices and repeat until the set of units cut at F_end stops changing (a fixed point).

**Noise**
- Per-unit standard error σ_u comes from the 32 texts.
- Each refresh shrinks the vector of price changes d by positive-part James–Stein: p̃ = p_prev + (1 − (n−2)σ̄²/‖d‖²)₊ · d.

**How the queue uses it online**
- Whenever memory is full, read the current freed bytes F and interpolate log p̃ linearly between the stored points.
- Lower the lowerable unit with least p̃/β.
- When every unit is at its lowest width, the text ends.

**Cost**
- The only per-text pricing time on record is 185 s (price271f, r3608). That gives about 1.6 GPU-h per point, if it carries over to state gradients at a low-bit allocation; check that first.
- At bisection depth 2 with 2 iterations: about 5 points × 2 × 1.6 ≈ 16 GPU-h per cap ratio, so about 32 GPU-h for .50 and .60.

## 3. Cheapest decisive test (about 2.3 GPU-h, no labels)

1. On calibration text at .50, run X's queue offline to a_mid, the allocation where half of its final state bytes have been freed. This costs only queue time.
2. Price once at a_mid: about 1.6 GPU-h.
3. Read the ratio p_u(a_mid)/p_u(a₀) for the cuts X makes after a_mid.
4. Continue from a_mid to the same F_end two ways: X's order, and the order from the re-taken prices.
5. Measure mean per-token KL against the exact model on 16 held-out calibration-type texts, teacher-forced on the exact model's own generations, out to 2,048 tokens after the last cut. Forward passes only: about 0.6 GPU-h.

**What kills it**
- The confidence interval of the price ratio contains 1. The cause is then B or C, and re-pricing is dead.
- Or the re-taken order's held-out KL is not lower than X's beyond the paired 95 % bootstrap interval over texts.

**Forecast**
- The ratio should be above 1, given the 12× mispricing above; its size is unknown until measured.
- In accuracy, the record leaves only 0–2 points to win within the .50 wall. A full fix moves the wall itself only through the order of the last cuts, so expect gains mostly in held-out damage and in the late blocks at .60.

## 4. Nearest published work and what remains beyond it

- **Gradient price + DP (2610.39931):** taken at the exact model, a static plan.
- **[LampQ](https://arxiv.org/abs/2511.10004):** a Fisher metric, an integer linear program, then iterative bit updates. The abstract does not say whether sensitivity is re-estimated on the quantized model. It covers vision-transformer weights.
- **[IMPQ](https://shanbhag.ece.illinois.edu/publications/IMPQ-ICASSP22.pdf):** re-evaluates sensitivity after each precision reduction, with fine-tuning, on weights.
- **[ScaleBITS](https://arxiv.org/html/2602.17698v1):** progressive sensitivity with greedy search under a global memory budget. It covers weights only.

None of them re-takes a gradient through a recurrence, using the real codec error, along the path of an online queue under a cap during generation. None covers state heads and KV heads in one queue. None has noise shrinkage of the refreshed prices or a fixed-point rule for when to re-price.

**What stands against it:** G-57 ("2비트 기준 모델을 쓰지말라니까? 이미 손상이 많이되서 정보를 얻을수가 없는데") rejected costs measured from a fixed all-2-bit base. Here the base is the allocation the queue is actually in when it decides, and the path starts from exact prices. Still, a_mid is heavily damaged, so the user should confirm this reading of G-57 before the run. G-56 ("state 오차를 반영하는게 더 좋은 모델링 아닌가?") supports it.

**Dropped:** the plan with 48–112 of 128 key rows is pruning and is not used (12-30 05:43).

Requirements:
- 12-26 02:41 (gradient as the natural score; say what fails and repair that): met. The failure is the exact-base operating point, and the repair moves only that.
- 12-26 03:20 (beating the gradient is not the goal; choose the score that fits): met. The proposal stays a gradient, re-taken where the dynamic queue actually is.
- 12-29 17:00 (find a better score, measured to be better): met by the held-out KL test, with its kill rule.
- G-89 and 12-28 21:44 (accuracy never builds the score): met. Prices and the test use only log-probs and KL.
- 12-29 23:41 (no token positions; units are one state head and one KV head's K or V) and G-62 (no groups): met.
- 12-30 05:43 (pruning is no contribution): met. The key-row plan is excluded.
- G-57 (no heavily quantized base): in tension. Only the queue's own reached allocation is used; the user's confirmation is asked.
- G-56 (reflect the other state errors): met by taking the gradient at a.
- 12-28 07:49 (the text ends at the wall): met in the queue rule.
- 12-28 facts ("no hand-set values"): met. Re-pricing points come from bisection on order changes, shrinkage from James–Stein, H = 2,048 from X.
- G-44 / G-50 (no stride 1): met. No stride-1 measurement is used.


