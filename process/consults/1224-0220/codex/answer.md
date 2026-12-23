**Test one late switch now.** The opportunity is to spend unused early memory. There is no evidence that many small reductions improve quality.

### 1. What the results support

**KV.** R1 recovered 10.8 points [3.3, 18.3] over static KV2 at the same KV peak, finishing 2.5 points below static KV4. That supports delaying an unavoidable KV2 tail. R4 strengthens the case for protecting KV3 with the new codec, especially on MATH. It supplies no dynamic or ZebraLogic-specific estimate.

**State.** In R2, delaying state compression gained 8.0 points over starting compressed at KV3. It tied progressive KV with FP32 within uncertainty (+0.4 [−2.0, 2.8]). Combining them scored 55.3 versus 60.7 and 60.3. Gains need not add.

R5 attributes approximately 70% of the finishing gap to subsequent writes. A good prefix cannot insure a bad tail. That equal-byte handover measures finishing, so extrapolating to precision changes and accuracy needs testing.

### 2. Order under a hard cap

First shed surplus KV precision toward 3 while preserving reliable state writes. Then compare two branches.

FP16 → S7 saves 18.2 MB once. KV3 → KV2 saves 2,048 bytes per cached token, overtaking that saving around 8,870 tokens and reaching 33.6 MB at cap. The crossover prices bytes only.

- **144.8 MB.** FP16/KV3 fits throughout (142.6 MB). Try that baseline before adding switches.
- **128 MB.** Keep KV3 and switch FP16 → S7 late (124.4 MB final), provided S7 sustains writes. R4 favors this endpoint over FP16/KV2 by 3 points overall. If vulnerable heads fail, preserve them and cut KV earlier.
- **96 MB.** Both cuts are necessary among these endpoints (S7/KV2 costs 90.9 MB). Compare both orders. Cutting KV first buys reliable writes for longer. Cutting state first delays the MATH-sensitive KV2 tail.

### 3. Search over paths

Choose block-aligned switch times and supported plans \(p_t=(b_{1:768},k_{1:8})\) of state-head and KV-layer widths. Start with at most two downward moves and include static paths.

For every cached length through 16,384 require

\[
S(p_t)+8.4\,\mathrm{MB}+tK(p_t)+X_t\le B.
\]

Count prompt tokens, packed metadata and padding. \(X_t\) covers peak extra live bytes during conversion, including any old representation still resident. Stream repacking in tiles.

Minimize

\[
\sum_t P(L\ge t)
[d_t(h_t,p_t)+c_t(h_t,p_{t-1},p_t)+\lambda T_t].
\]

Estimate survival from unlabeled traffic conditional on prompt length. Stress-test all runs reaching cap. Retain hard feasibility regardless of survival.

History \(h_t\) tracks accumulated damage. Charge conversion distortion once against an identical-prefix control, plus measured repack time \(T_t\). Propagate residual damage into later running costs without double counting.

### 4. Why R3 failed

R3 already lost before switching. Its initial plan was unsafe. Independent JSD rankings missed write dynamics, and monotone widths locked in mistakes. Additional harm from repeated conversion remains unidentified.

On generic traces, estimate per-head missed updates relative to grid size, old-content decay, recovery and downstream read impact over multiple horizons. R6 flags both 3–4-bit stalled writes and 2-bit forgetting. Measure KV-layer read distortion by age and requantization history.

Validate rankings and interactions on held-out traces. Beam-search a length-indexed graph of vetted plans with damage summaries, retaining safe starts and static controls.

### 5. Prior work and remaining claim

- [PM-KVQ, ICLR 2026](https://arxiv.org/abs/2505.18610) already lowers KV widths progressively under a memory budget.
- [Dynamic Memory Compression](https://arxiv.org/abs/2403.09636) learns online merge/append decisions so retained capacity grows with length at a target compression ratio.
- [Shin, 2026](https://arxiv.org/abs/2611.38968) already studies joint hybrid memory quantization.

The candidate contribution is **write-aware joint scheduling under a fixed byte ceiling**, with measured transition peaks and gains over the best single switch.

### 6. Cheapest falsifier

At 128 MB, fork existing FP16/KV3 trajectories at 14,080 cached tokens (approximately 127.3 MB before scratch, move earlier if needed). Convert once to existing S7 and continue only survivors. Reuse earlier completions and matched static S7/KV3 scores if available.

Pair prompts and seeds, count cap failures, and report accuracy and finishing separately. Kill this branch on peak violation or if the paired accuracy gain’s 95% upper bound falls below a prespecified worthwhile gain (suggest 1 point). A wide interval is inconclusive.

Run this alongside root-cause work. Defer learned schedule selection until the costs predict write failures.

*Workspace note: approval to write `answer.md` failed, so the answer is provided here.*

```
POSSIBLE    Yes for sparse switches. Joint gains remain unproven.
ORDER       Trim KV to 3, then protect late writes and test both branches.
SEARCH FORM Survival-weighted constrained path search.
FIRST TEST  FP16 to S7 at fixed KV3 versus static S7.
WHEN        Pilot now. Learn the allocator after validating write costs.
```