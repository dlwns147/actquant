**1. ROOT CAUSE**
When a mixed-precision recurrent state (bit-width $b$, fp8 write-queue length $q$) and a growing KV cache are lowered irreversibly together under fixed memory, X’s myopic additive price misses both the multiplicative coupling between $q$ and *future* KV-forced drops in $b$ and the multi-thousand-token accumulation of state error over time held.

Every $q$ tokens, state head $h$ flushes queued updates into the quantized state:
$$M_k = Q_b(\Phi_k M_{k-1} + U_k) = \Phi_k M_{k-1} + U_k + e_k(b, q),$$
where $\Phi_k = \prod_{j=1}^q A_{(k-1)q+j}$ has effective per-token retention $\gamma_h \in (0,1)$. Held for $\tau = t - t_0$ tokens at $(b,q)$, the state error $\delta_t = M_t - M_t^*$ accumulates as
$$\mathbb{E}\!\left[\|\delta_t\|^2\right] = \sigma_h^2(b,q)\frac{1-\gamma_h^{2\tau}}{1-\gamma_h^{2q}} \approx \frac{\sigma_h^2(b,q)}{q}\cdot\frac{1-\gamma_h^{2\tau}}{2(1-\gamma_h)}.$$
Because $\sigma_h^2(b,q)$ scales with $\Delta_b^2$ (plus dead-zone write loss growing as $\Delta_b/(\sqrt{q}\,\sigma_\Delta)$), the error rate is **multiplicative** in $(b,q)$ ($\partial^2/\partial b\,\partial q \neq 0$). A myopic price evaluates cutting $q$ at the *current* high $b=8$ (where $\Delta_8^2/q \approx 0$) and cuts $q$ early; later KV growth irreversibly forces the same head to $b=2$ with $q=0$, multiplying its error rate $\sim 8\times$ over $10^4$ tokens. Meanwhile X never reclaims the 1.62 MB write queue (2,112 B/head) to move the .50 length wall.

*Supporting facts:* V won +3.2 at 4K (reach beat short accumulation) but crashed to -5.0 (8K) and -8.2 (16K), lengthening 16K puzzles by 1,300 tokens. Step 213 shows state damage grows 1.45× from 2.2K to 10.2K tokens held (0.075→0.152 nats/tok) while KV stays flat (0.011), and drops to 1.19× at $q=0$ because error saturates earlier. At .50, 32–40% of texts hit the wall; .60 gains +9.2/+8.1/+5.1 pts beyond it, while bit-reordering within the wall caps at 0–2 pts.
*Against it:* The full write queue buys only 384 tokens (modest at 16K), and exact 16-bit vs 7 MB shows maths (-28.7) and puzzles (0.0) respond oppositely on length, which a symmetric error model does not exploit.

**2. SOLUTION**
Offline on calibration text, estimate per state head $h$: effective retention $\gamma_h$, first-order log-prob sensitivity $g_h$, and coupled flush error $\sigma_h^2(b,q)$ over the $5\times 4$ grid of $(b,q)$ (22 floats/head, 67 KB total).

At memory-full token $t$ with remaining horizon $H = L - t$, replace X’s myopic rate with the **trajectory-coupled Bellman marginal cost per freed byte**. For a queue cut $q \to q'$ on head $h$, integrate the future coupled rate along the head’s expected KV-forced bit trajectory $b_h(\tau)$ (from current $b$ down to $b_{\min}$):
$$J_h(q \to q'; t) = g_h \int_t^L \left(\frac{\sigma_h^2(b_h(\tau), q')}{q'} - \frac{\sigma_h^2(b_h(\tau), q)}{q}\right)\frac{1-\gamma_h^{2(L-\tau)}}{1-\gamma_h^2}\,d\tau.$$
Score state bit cuts $b \to b'$ with the same closed-form kernel at current $q$, and KV cuts with their flat rate $d_j H$. Always lower the unit minimizing $J/\Delta B$.

*Cost:* 67 KB metadata; closed-form exponential evaluation at memory-full events (<0.1% FLOPs, zero extra runtime memory, hardware-friendly).
*Difference from X (and V):* Unlike X, it reclaims the 1.62 MB write queue to extend the .50 wall by 384 tokens. Unlike V, integrating over future $b_h(\tau) \to 2$ automatically blocks early queue cuts at high $b$, dropping $q$ only once $b$ is already low and $H$ is small—fastest-decay heads first—preventing pre-wall puzzle lengthening.

**3. WHY OURS**
Nearest papers: **PM-KVQ** (https://arxiv.org/abs/2505.18610) does progressive KV quantization alone (no recurrence, no write queue, flat error); **LeapQuant** (https://arxiv.org/abs/2609.38166) and **Preserving Updates / LRB+BDR** (https://arxiv.org/abs/2610.15709) introduce per-window/low-rank write queues for *fixed* state bit-widths. None handles irreversible online lowering of $(b,q)$ against a growing KV cache. With fixed widths, $b$ is known when $q$ is chosen; with KV alone, neither the write queue nor $\gamma_h$-amplified drift exists.

**4. SIZE**
Expected gain over X at .50: **+4.0 to +5.0 pts (4K)**, **+2.5 to +3.5 pts (8K)**, **+1.2 to +1.8 pts (16K)**. At .50 (5.75 MB 2-bit state + 4.2 MB exact window; 0.59 MB per 128 tokens of 2-bit KV), X’s wall falls ~690 / ~930 / ~1,420 tokens short of 4K / 8K / 16K, where .60 gains +9.2 / +8.1 / +5.1 pts beyond the wall. Adding 384 clean tokens covers 56% / 41% / 27% of those gaps (~+5.1 / +3.3 / +1.4 pts, slightly discounted for $q=0$ noise over the final 384 tokens).

**5. KILL TEST**
Run 200 items (1 seed) at .50 on 4K and 16K comparing our coupled Bellman $(b,q)$ schedule against X and V (~2 GPU-hours, including 15 min calibration for $\gamma_h, \sigma_h^2(b,q)$).
*Kills it:* Pre-wall 16K puzzle length exceeds X by >100 tokens, or net gain over X is <+2.0 pts at 4K or <+0.5 pts at 16K.
*Prediction:* Pre-wall puzzle length within ±30 tokens of X; net gain +4.2 pts (4K) and +1.5 pts (16K), reversing V’s -8.2 crash.

**6. CONFIDENCE AND WEAKEST POINT**
**Confidence: 65%.** Weakest point: the gain is ceiling-capped by the 1.62 MB write queue (384 tokens), which is a shrinking fraction of context at 16K; beating X by >3 pts at 16K would additionally require reducing the 4.2 MB exact window or 2-bit state scale overhead.
