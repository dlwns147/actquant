### 1. Is WHICH unit goes down WHEN at its ceiling?

**Yes.** Under the fixed units (768 state heads, 64 KV K/V heads), fixed codecs, and fixed caps, ordering cuts has reached its practical ceiling.

- **Competing explanations:**
  - *H1 (Byte-wall ceiling):* Every lowering order hits the exact same byte floor at the exact same token. Counting the almost-uncut `.80` arm at the tight cap's reach leaves only `+1.5 / +3.2 / -3.2` pp at N4 / N8 / N16 `.50` and `+1.0 / +1.5 / -1.2` pp at `.60` (no 95% CI above 0; Step 257). Ended texts are already 95–100% right, and `.50` texts are no longer than `.80` (`0.975–1.003x`, Step 258). On counters `.60`, X (`70.6%`) already equals nothing cut (`70.6%`). Greedy is within 1% of exact DP, cross terms are small (`(sum S)^2 / sum S^2` = `0.77–1.22` state, `1.19` KV), KV 3→2 order repeats at Spearman `0.971`, and reweightings (KV/state rate `0.25x/4x/8x`, age, position, learned joint-cut prices) are level or worse (Steps 243, 271b, 273).
  - *H2 (Untested lowered-state base for pricing, Fact 2):* Step 275 varied only the KV base (`3/2` bit) while keeping state exact. *Prediction of H2:* pricing KV/state from a lowered state base shifts the queue enough to recover a substantial share of the `7.3` pp gap on counters `.50` (`63.3` vs `70.6`). *Why H1 is better supported:* (i) on state heads, joint-cut pricing (measuring heads alongside other lowered heads) lost `+6.1%` KL to X on real queues (Step 243); (ii) on counters `.50`, even shuffling all 64 KV units only moved accuracy by `-1.6 [-3.3, 0.0]` pp (Step 273); (iii) on natural items, the `.80` truncation bound caps *any* ordering at `0–2` pp.
- **Still unexplained:** Why X's fixed-text first-order price over-predicted V, T, and the write correction on free generation (`+6–10` forecast vs `+2.3` or negative measured)—likely closed-loop token feedback. That remains open, but it cannot unlock more than `0–2` pp inside the fixed byte wall.

---

### 2. What most improves the METHOD itself inside the user's limits

At `.50`, **32–40% of X's texts are stopped by the byte wall** (`5.75 MB` 2-bit state = `768 × 7,488 B`; `0.59 MB / 128 tok` 2-bit KV; `4.2 MB` 128-token exact window). Moving from `.50` to `.60` adds `+11.0 / +8.3 / +3.0` pp at 4K / 8K / 16K, of which `+9.2 / +8.1 / +5.1` pp are texts finishing past the `.50` wall. Because KV uses one fixed code (KIVI+rot, no token positions or eviction) and removing the PW queue at 2 bit failed (arm V: `-3.3 [-6.4, -0.2]` pp pooled), the largest legal improvement to the method itself is **extending the state storage codec (G-97) to shrink per-head key-subspace rank dynamically in the same price-per-byte queue**.

**Method: Joint Bit–Rank Dynamic State Shrinking**
1. **Offline basis (zero hand-set constants):** On the same 32 calibration texts used for X's prices, compute each state head's key-query second moment $C_h = \frac{1}{NT}\sum_t (k_{h,t} k_{h,t}^\top + q_{h,t} q_{h,t}^\top) \in \mathbb{R}^{128\times 128}$ and store its orthonormal eigenvectors $U_h \in \mathbb{R}^{128\times 128}$ sorted by descending eigenvalue.
2. **State menu:** Extend head $h$'s options from $(w, 128)$ with $w \in \{8,6,4,3,2\}$ to $(w, r)$ with $r \in \{128, 64, 32, 0\}$ ($r<128$ evaluated at $w \in \{4,3,2\}$; $r=0$ drops the head's state and PW queue to `0 B`).
3. **In-space GDN update & mid-generation cut:** When memory fills and head $h$ is cut from $r_1 \to r_2$, project its resident state and $K=8$ buffered PW keys once: $\tilde{S}_h \leftarrow S_h U_{h,:r_2} \in \mathbb{R}^{128\times r_2}$ and $\tilde{k}_i \leftarrow U_{h,:r_2}^\top k_i$. Subsequent tokens run the identical GDN recurrence in $\mathbb{R}^{128\times r_2}$ using $\tilde{k}_t = U_{h,:r_2}^\top k_t$, $\tilde{q}_t = U_{h,:r_2}^\top q_t$:
   $$\tilde{S}_t = \alpha_t \tilde{S}_{t-1}(I_{r_2} - \beta_t \tilde{k}_t \tilde{k}_t^\top) + \beta_t v_t \tilde{k}_t^\top, \qquad o_t = \tilde{S}_t \tilde{q}_t$$
   For $r_2 = 0$, $o_t = 0$. Hardware cost: two $128 \times r_2$ matvecs ($256 r_2$ MACs) offset by a smaller $128 \times r_2$ state write; PW stays active on every $r>0$ head.
4. **Unified pricing & greedy queue:** Price every $(w, r)$ on the 32 calibration texts with X's exact first-order formula $p_h(w,r) = \frac{1}{2}\max(\text{mean } I, \text{mean } S^2)$ against the exact state. Take each head's lower convex hull of $(B_h(w,r), p_h(w,r))$ so dominated pairs are pruned automatically. Merge the resulting marginal steps $\Delta p / \Delta B$ into X's single greedy queue alongside the 64 KV units.

- **Forecast & source:** Compressing the state floor from `5.75 MB` to `~2.2 MB` (mean rank ~36–48 at the wall, consistent with SPARE's 4× compression) frees `~3.5 MB`, adding **~760 tokens** of 2-bit KV reach (`0.59 MB / 128 tok`). Scaling linearly from the measured `.50→.60` reach gains (`+9.2 / +8.1 / +5.1` pp over `~5.4 / 9.7 / 16.1 MB` added at N4 / N8 / N16): **+5 to +6 pp at N4 `.50`**, **+2.5 to +3 pp at N8 `.50`**, **+1 pp at N16 `.50`**, and **+2 to +4 pp on counters `.50`** (keeping ~6 extra KV blocks at 3 bit). At `.60`, **~0 pp** (memory never fills at `.60`, so this does not resolve the `.60` tie with PM-KVQ on GGA+PW mean-5-bit).
- **Cheapest killing test (~2.5 GPU-h):** Fit $U_h$ and $p_h(w,r)$ on the 32 calibration texts (~0.5 GPU-h), then run N4 `.50` (400 texts) and counters `.50` (100 texts) vs X (~2 GPU-h). **Kill if:** freeing $\ge 2.5\text{ MB}$ at the floor fails to beat X by **$\ge +3.0$ pp on N4 `.50`** (95% CI lower bound $\le 0$), or loses **$> 2.0$ pp before X's `.50` wall**, or loses **$> 2.0$ pp on counters `.50`**.
- **Nearest published work:** **SPARE** (arXiv:2611.07552) uses fixed offline PCA key-side projection $S_t U_h$ with in-space updates (up to 4× state compression), and **FastRebase** (arXiv:2612.28739) uses online QR subspace recycling with a residual buffer. Neither combines low-rank projection with mixed-precision quantization, neither shrinks rank dynamically mid-generation, and neither trades state rank against a growing KV cache under a fixed memory cap. **PM-KVQ** (arXiv:2505.18610) and **arXiv:2611.38968** do not touch state rank.

---

### 3. Order: Measured peak memory vs. Qwen3.5-9B vs. this method

1. **Measured peak memory FIRST (or in parallel with the 2.5 GPU-h test):** CHARTER §1.1 D1 requires equal *measured peak* memory, not ledger bytes. Every current arm uses ledger bytes; allocator fragmentation or metadata could shift the `.50` comparison before new kernels are built.
2. **Bit–rank killing test SECOND (on 4B):** Tests an actual improvement to the method itself at <3 GPU-h.
3. **Qwen3.5-9B THIRD:** Replicating X on 9B before testing a method upgrade only repeats a method that is already at its ceiling on 4B and still reads as "state quant + dynamic KV quant combined."

**Limit note (`facts.md` vs `user_words.md`):** `facts.md` states "added forgetting is excluded," whereas the latest user quote (2026-12-29 15:2x) permits forgetting *if* it holds generally across long-output tasks with trade-offs weighed. It remains excluded here only because Step 268 (r3572) refuted generality on counters (`-21.2 [-25.2, -17.3]` pp). Also, extending state heads to rank cuts adds a compression axis alongside `{8,6,4,3,2}` bit; confirm this falls under G-97 before building packed kernels.

Requirements:
- 2026-12-24 02:20 / 2026-12-28 01:15 & 07:49 (fixed memory cap `.50/.60`, dynamic shrinking during generation, stop when lowest and full): met; joint bit–rank queue shrinks dynamically under the same cap and stops at the new floor.
- 2026-12-29 23:41 & 2026-12-27 19:33 / G-62 (units = single state head and single KV head's K/V; no token positions, no grouping): met; all bit and rank cuts act per state head, KV stays per head K/V.
- 2026-12-28 01:45 & 08:28 (one KV code in all arms; PW in every state-quant arm): met; KV code unchanged, PW kept on all active ($r>0$) state heads.
- G-97 2026-12-19 (hardware-friendly state storage/codec changes allowed): met; static $U_h$ in-space projection is linear, reduces state-update FLOPs, and requires no online SVD.
- G-89 2026-12-18 & 2026-12-28 21:44 / 08:57 (no accuracy in score/calibration, no heuristics): met; $U_h$ and $p_h(w,r)$ come solely from the 32 calibration texts, with convex-hull pruning and no hand-set thresholds.
- 2026-12-29 15:2x (forgetting only if general on long-output tasks with trade-offs): met; excluded because r3572 lost `21.2` pp on counters.
- 2026-12-28 15:50 & 2026-12-29 17:00 (improve the method itself, not just beat weak rivals): met; targets the byte wall directly and puts the 4B method test ahead of 9B replication.
- CHARTER §1.1 D1 & §3b (equal measured peak memory): met; prioritizes measured peak memory verification before kernel investment or 9B runs.
