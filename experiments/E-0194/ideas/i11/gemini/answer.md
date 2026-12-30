### 1. Mechanism and Competing Explanations

In X's last plan (37.7 m nats total KL; 26.9 state, 10.2 KV), 70% of total KL sits in 301 3-bit heads (~16 m nats, top 64 holding ~8 m nats) and 162 slow 2-bit heads (10.2 m nats, underpriced 2.4× against X's 4.3 forecast), while 271 fast 2-bit heads (1.9 m nats) and KV (10.2 vs 10.6) are forecast accurately.

**Best-supported mechanism for why these cuts are so dear: supercritical scale-state feedback coupled with 2-bit dither clipping.**
At each write, the codec refits alternating row/column max-abs scales $(r_i, c_j)$ directly to the noisy state $S' = S^{\text{true}} + E_t$. For a head with effective per-write retention $\rho_h = \mathbb{E}[\alpha_t(1-\beta_t\|k_t\|_2^2/d)]$ and per-write noise variance $\kappa_w \Delta^2$ ($\kappa_w = 1/12$ for nearest rounding, $1/3$ for 2-bit quad dither—4× larger), accumulated noise std scales as $\sqrt{\kappa_w/(1-\rho_h^2)}\,\Delta$. Taking $\max_j |S'_{ij}/c_j|$ over $d=128$ entries injects an upward bias $\approx C_d \sigma_E$ ($C_d \approx \sqrt{2\ln 128} \approx 3.1$), giving closed-loop scale-feedback gain
$$\gamma(w, \rho_h) = C_d \sqrt{\frac{\kappa_w}{1-\rho_h^2}} \cdot \frac{2}{2^w - 1}.$$
- At $w=4$, $\gamma \ge 1$ only for $\rho_h \ge 0.993$ (~38 ultra-slow heads, matching the measured 3.2–3.5× scale inflation and 91–92% error drop under unrounded scales).
- At $w=3$, the step size widens 2.14×, pushing $\gamma \ge 1$ down to $\rho_h \ge 0.967$ (half-life $\ge 21$ tokens), sweeping most slow 3-bit heads into scale feedback.
- At $w=2$ with quad dither, $\gamma(2,\rho_h) \ge 5.7$ for every slow head (half-life $\ge 32$): noise either inflates $(r,c)$ or saturates the 4-level grid under $\pm 0.5\Delta$ dither, producing the observed old-content erasure ($a \approx -0.01$/write). Fast heads (half-life $<32$) decay $E_t$ before it accumulates, so X's forecast holds.

**Competing explanations for the 2.4× underpricing of slow 2-bit heads (still open):**
- **H1 (Warmup/horizon bias):** X averages single-head error over tokens $0\text{–}2048$ from a clean state, whereas slow heads' scale inflation and $(1+a)^t$ erasure ramp past 1,024 tokens; step 296 evaluates the already-warm state at $4436\text{–}6484$. Predicts single-head warm KL $\approx 2.4\times$ cold KL.
- **H2 (First-order linearization breakdown):** $\max(\overline{I}, \overline{S^2})/2$ linearizes KL around $S^{\text{exact}}$; $O(1)$ relative state error makes true single-head KL super-quadratic even at $0\text{–}2048$. Predicts single-head cold KL $\approx 2.4\times$ X's forecast.
- **H3 (Multi-head interaction):** 162 slow heads losing old content together shift the Jacobian operating point or compound nonlinearly. Predicts joint warm KL $\approx 2.4\times$ sum of single-head warm KLs.

**One decisive measurement:** On the 8 step-296 texts, evaluate single-head true KL (only head $h$ at 2 bit, rest 8 bit) on 32 slow 2-bit heads (top 16 + 16 stratified) over both $0\text{–}2048$ (cold) and $4436\text{–}6484$ (warm). The exact identity
$$2.4 = \underbrace{\frac{K_{\text{single,cold}}}{F_{\text{cold}}}}_{\text{H2}} \times \underbrace{\frac{K_{\text{single,warm}}}{K_{\text{single,cold}}}}_{\text{H1}} \times \underbrace{\frac{K_{\text{joint,warm}}}{K_{\text{single,warm}}}}_{\text{H3}}$$
separates all three in ~32 short replays.

---

### 2. Why Reordering Alone Cannot Cut 10%, and What Follows (`E-Scale`)

**Reordering X's queue alone is exhausted:** At token 4,436, all 64 KV units are already at the 2-bit floor (21.8 MB), so 0 bytes can move from KV; 433 of 768 heads must sit at 2 bit. Step 294 already tested 80 orders (including a learned predictor and upweighting slow heads) on real gradual queues and reached at best $0.991\,[0.974, 1.009]$ of X's KL ($\le 2.6\%$ upper bound). Reaching $\ge 10\%$ at the same bytes therefore requires changing **how a head is lowered** (the codec).

**Method (`E-Scale`: Exogenous Delta-Rule Scale Recursion):** Break scale-state feedback ($\gamma \equiv 0$) at **0 extra bytes** and $O(d)$ ops per write (128× fewer scale-refit FLOPs than $O(d^2)$ alternating max-abs).
1. **While $w \ge 6$ (8 or 6 bit):** Keep existing alternating max-abs $(r,c)$ (noise negligible).
2. **At lowering step $t_{\text{cut}}$ ($w \ge 6 \to w \le 4$):** Initialize row/column L2 norms $R_i = \|S_{i,:}\|_2$, $C_j = \|S_{:,j}\|_2$ from the clean 8/6-bit state, stored in the existing 256 FP16 $(r,c)$ slots (0 extra bytes).
3. **At every write $t > t_{\text{cut}}$** folding exact PW entry $(\alpha_t, \beta_t, k_t, v_t)$ ($\|k_t\|_2=1$, $d=128$):
   $$\eta_{r,t} = 1 - \frac{\beta_t(2-\beta_t)}{d}, \qquad \eta_{c,j,t} = 1 - \beta_t(2-\beta_t)k_{t,j}^2,$$
   $$R_i^{(t)} = \sqrt{\alpha_t^2 \eta_{r,t} (R_i^{(t-1)})^2 + v_{t,i}^2}, \qquad C_j^{(t)} = \sqrt{\alpha_t^2 \eta_{c,j,t} (C_j^{(t-1)})^2 + k_{t,j}^2 \|v_t\|_2^2},$$
   $$F^{(t)} = \sqrt{\sum_{i=1}^d (R_i^{(t)})^2}, \qquad s_{ij}^{(t)} = \lambda_w \frac{R_i^{(t)}}{F^{(t)}} C_j^{(t)}.$$
   Quantize $S'_{ij}/s_{ij}^{(t)}$ to $w$ bits using the existing nearest ($w\ge 3$) or quad-dither ($w=2$) codec and $(b,c)$ refitted on calibration text. If H1 holds in §1, also re-price X's queue under `E-Scale` on the warm tail ($1024\text{–}2048$).

**Constant sources:** $d=128$ (architecture); $\eta_{r,t}, \eta_{c,j,t}$ are the exact expected L2 contractions of $I-\beta_t k_t k_t^T$; $\lambda_w$ is the analytical 1D MSE-optimal uniform clipping factor for $\mathcal{N}(0,1)$ ($\lambda_4=3.19$, $\lambda_3=2.56$; $\lambda_2^{\text{dith}}=2.25$ minimizing $\Delta^2/3 + \mathbb{E}[(|x|-s+0.5\Delta)_+^2]$). Unlike previously tried "held grids" (which freeze scales and fail when state energy shifts), `E-Scale` updates scales exogenously from exact writes at every step.

**Cheapest decisive test, kill numbers, and forecast:**
- **Step 0 (oracle gate, ~2 min on 1 GPU):** Replay X's last plan (8 texts, 2,048 tokens) using unrounded-state oracle scales on all 2/3-bit heads. **Kills the line** if total KL drop $<15\%$ ($>32.0$ m nats).
- **Step 1 (`E-Scale` at identical bytes on the last half of X's queue):** **Killed** if KL drop $<10\%$ ($>33.9$ m nats) or $<50\%$ of the Step-0 oracle gain.
- **Forecast:** Exact gain is unknown until Step 0 runs; anchored on arXiv:2610.15139 (oracle scale yoking recovers 33% of INT4 excess NLL) and `facts.md` (91–92% error cut in 4-bit feedback heads), Step 0 is forecast at 20–35% off total KL and `E-Scale` at 10–20% at identical bytes.

---

### 3. Record and Nearest Published Work

- **Nearest published work:** **arXiv:2610.15139** (Jiang 2026) identifies scale-state feedback and tests non-deployable FP32-oracle scale yoking before falling back to static persistent INT4; **arXiv:2611.01864** (Nazari et al. 2026) uses stochastic rounding, value-axis grouping, and static decay-based bit allocation. Neither derives an exogenous delta-rule row/column L2-norm scale recursion initialized from clean high-bit scales at dynamic lowering ($8/6 \to 4/3/2$ bit) with 0 extra bytes and $O(d)$ update cost.
- **Limit check (`user_words.md` vs `facts.md`):** `facts.md` (12-28) requires a standalone method-claim and excludes added forgetting, whereas later user words (`2026-12-29 17:00` and `15:2x`) prioritize a better score/method/solution over a claim and allow forgetting if general on long-output tasks with trade-offs. `E-Scale` satisfies both (no added forgetting, no heuristics).

Requirements:
- G-97 (2026-12-19): `E-Scale` modifies the state codec at equal bytes (0 extra bytes) to reduce error accumulation and is hardware-friendly ($O(d)$ update, 128× fewer scale FLOPs than $O(d^2)$ refit).
- 2026-12-27 02:4x & 03:23 & 12-28 08:28: Keeps state widths $\{8,6,4,3,2\}$ with PW queue (8-bit ceiling) and KV widths $\{4,3,2\}$ starting at 4.
- G-62 (2026-12-17) & 2026-12-27 19:33–19:35 & 2026-12-29 23:41: Operates strictly per single state head and per KV head's K/V with no grouping and no token-position units.
- G-89 (2026-12-18) & 2026-12-28 21:44: Uses no right/wrong benchmark labels in the score or codec.
- 2026-12-26 02:44 & 2026-12-28 08:57 & 09:48: No hand-set heuristics or non-termination score; every constant ($d$, $\eta$, $\lambda_w$) is analytically derived from the delta rule and $\mathcal{N}(0,1)$.
- 2026-12-29 17:00: Targets a directly measured $\ge 10\%$ KL reduction at the same bytes rather than a claim-only repackaging.
- 2026-12-28 07:49 & 2026-12-30 05:43: No eviction and no key-row pruning; memory cap and stop rule unchanged.
