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