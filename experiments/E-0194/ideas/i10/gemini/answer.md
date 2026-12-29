### 1. Competing Explanations and Diagnosis

Three accounts compete to explain why X's price misestimates mid-queue KL (Fact 4: 7.8 vs. 4.9 m-nats/tok) and large single cuts (Fact 6: 4–40× too high), yet Fact 2's learned prices lost +4–6% KL to X on real gradual queues:

- **E1 (Underdetermined regression + optimizer's curse):** The space has $p = 3{,}200$ non-base unit-width indicators ($768\times 4$ state + $64\times 2$ KV; `question.md` counts 3,264 by including 64 base KV states). Fitting $p=3{,}200$ weights from ~40 random/block plans leaves huge estimation variance; unmeasured search hunts negatively biased (underpriced) units, while unweighted MSE is dominated by catastrophic random plans (e.g., L0h16/17 at 4-bit = 419 nats, step 239).
- **E2 (Systematic codec mispricing by X):** Real closed-loop cuts remain nearly additive (power 0.98, step 236a; cross terms 0.77–1.47, Fact 7), but X's first-order price overprices cheap cuts ~6.5× and 8→2 / K 4→2 jumps 4–40× (Fact 6) while missing scale-feedback inversions (step 239).
- **E3 (No KL room over X):** X already ranks low-KL gradual cuts near-optimally.

**Predictions and best-supported account:** E3 predicts perturbations around X's gradual queue match $\mu_0 P_X$ up to noise, leaving $<3\%$ KL gain. **E1+E2 is best supported**: even Fact 2's crude 40-plan fit *beat* X by 16–23% KL at the .50 end state (steps 236b, 240b) and failed only in the low-KL regime (2–6 MB) where unmeasured underpriced picks dominated.

**Still unexplained:** How much of Fact 4's 1.6× mid-queue gap is per-unit mispricing versus operating-point interaction (Fact 7's running half-way prices test this), and whether $\ge 10\%$ lower KL improves accuracy past the .50 length wall (within-wall room is ~0–2 pp unless lower KL shortens traces).

---

### 2. Predictor-Loop Design

**Nested-path scoring (from Fact 3):** Because KL/token $r(\pi)$ is flat once cuts stop (2.9–3.2 m-nats/tok over 2,048 tokens), total KL along any nested path $\pi_0 \succeq \dots \succeq \pi_K$ under cap $C$ is the dwell-time integral of static-plan rates:
$$\widehat{\text{KL}}(\pi_{0:K}; C) = \sum_{k=0}^{K} \Delta T_k\, r(\pi_k), \qquad \Delta T_k = \max\!\bigl(0,\min(T(\pi_k), N) - T(\pi_{k-1})\bigr)$$
where $T(\pi) = \lfloor (C - B_{\text{win}} - B_S(\pi)) / b_{KV}(\pi) \rfloor$ is the token where plan $\pi$ fills cap $C$ ($B_{\text{win}}$ = 128-token exact window). Thus 2,048-token static replays (10 GPU-s/plan-window, Fact 5) directly score gradual queues at both .50 and .60.

**Predictor form and prior:** Encode $\pi$ by binary indicators $z(\pi) \in \{0,1\}^{3200}$ over non-base $(u,w)$ choices, with X's calibrated per-token prices $p^X \in \mathbb{R}_+^{3200}$. Model $r(\pi) = z(\pi)^\top \theta + \varepsilon_\pi$ with Gaussian prior anchored on X and relative observation noise:
$$\theta \sim \mathcal{N}\!\bigl(\mu_0 p^X,\; \Sigma_0\bigr), \quad \Sigma_0 = \operatorname{diag}\!\bigl(\tau_{\text{rel}}^2 (p^X)^2 + \tau_{\text{abs}}^2\bigr), \quad \operatorname{Var}(\varepsilon_\pi) = \sigma_{\text{rel}}^2 r(\pi)^2 + \sigma_{\text{floor}}^2$$
Relative noise weighting prevents catastrophic plans from drowning out the low-KL regime and matches Fact 5's multiplicative codec noise ($\le 1.9\%$). Fit $(\mu_0, \tau_{\text{rel}}, \tau_{\text{abs}}, \sigma_{\text{rel}})$ each round by Type-II maximum likelihood (empirical Bayes)—no hand-set constants. Posterior mean $\hat{\theta}$ and covariance $\Sigma_{\text{post}} = (\Sigma_0^{-1} + Z^\top W Z)^{-1}$ are closed-form ($W = \operatorname{diag}(\operatorname{Var}(\varepsilon_{\pi_i})^{-1})$). For any nested path with dwell-weighted vector $\tilde{z} = \sum_k \Delta T_k z(\pi_k)$, the path posterior is $\mathcal{N}(\tilde{z}^\top \hat{\theta},\; \tilde{z}^\top \Sigma_{\text{post}} \tilde{z})$.

**Initial plans (Round 0):** Do not sample uniform random plans. Measure X's 8 checkpoints along the N4 .50 queue (12.5%–100% freed bytes). At the 4 critical checkpoints (25%, 50%, 75%, 100%), measure 40 on-manifold perturbations each: 30 incoherent byte-matched swaps of 32 individual units near the active frontier (no head groups), plus 10 large-jump probes (8→2 state, 4→2 KV) where Fact 6 saw 4–40× mispricing. Total Round 0 = 168 plans.

**Uncertainty-aware search:** Each round builds two nested paths by greedy marginal cost per freed byte:
1. **Optimistic (LCB)** minimizing $\tilde{z}^\top \hat{\theta} - 1.96\sqrt{\tilde{z}^\top \Sigma_{\text{post}} \tilde{z}}$ to expose and *measure* whatever the fit currently underprices.
2. **Pessimistic (UCB)** minimizing $\tilde{z}^\top \hat{\theta} + 1.96\sqrt{\tilde{z}^\top \Sigma_{\text{post}} \tilde{z}}$ for deployment; unmeasured units retain large variance and revert to X's prior, preventing Fact 2's underpricing failure.

Rounds 1–3 each measure 120 plans (60 checkpoints/swaps around LCB, 40 around UCB, 20 trust-region 32-unit swaps).

**Texts, rounds, and compute:** Split 16 non-benchmark calibration texts into 8 train / 8 validation. Score each training plan on 4 train texts (40 GPU-s/plan). Four rounds (528 plans = 2,112 plan-windows) take ~0.75 h on 8 GPUs. After each round, score the UCB path on real gradual queues over the 8 validation texts at .50 and .60.

**Cheapest decisive test and kill rule:** Run Rounds 0–1 (~2.5 GPU-h). **Stop** if after Round 1 either (a) empirical-Bayes $\hat{\tau}_{\text{rel}} < 0.15$ (insufficient residual mispricing to reach −10% KL), or (b) on the 8 validation texts at N4 .50, real-queue UCB KL is $\ge 1.00\times$ X *and* LCB KL is $> 0.97\times$ X.

**Forecast:** **−10% to −20% KL** vs. X at N4 .50 and **0% to −5%** at .60 (source: steps 236b/240b already achieved −16% to −23% at .50 end; Fact 6 shows 4–40× per-cut overpricing). Accuracy gain at .50: **unknown; measure only after KL passes** (within-wall room is ~0–2 pp unless lower KL shortens traces).

---

### 3. Record and Literature Check

- **Record alignment:** The 2026-12-30 05:47 quote directly requests this predictor loop; 2026-12-30 05:45, 2026-12-26 18:4x, and G-87 reopen KL/JSD metrics, superseding `CHARTER.md §3`'s old J-variant ban. 2026-12-29 17:00 makes beating X the objective without requiring novelty here.
- **Nearest published work:** **AMQ** (`arXiv:2509.12019`) runs iterative MLP/RBF surrogate search on JSD for static *weight* quantization (~10,250 evals), lacking prior-anchored Bayesian UCB for $p \gg n$ (~500 evals), nested dynamic-path scoring, and hybrid state+KV. **MOSAIC** (`arXiv:2610.25431`) uses an MLP surrogate for static KV *eviction* scored on benchmark tasks (violating G-89), without uncertainty-penalized deployment or recurrent state. **PM-KVQ** (`arXiv:2505.18610`) and **Downshift** (`arXiv:2612.18060`) lower KV progressively without whole-plan surrogate search or joint state allocation.

Requirements:
- 2026-12-30 05:47 ("배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼"): iterative fit → search → measure picks → refit loop predicting whole-plan KL.
- 2026-12-30 05:45 & G-87 ("jsd 등 다양한 걸 고려하라했는데"): KL is used as the target score, superseding CHARTER §3's old J-variant exclusion.
- 2026-12-29 17:00 ("기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표"): designed to beat X on real gradual queues using standard Bayesian/active-search tools without claiming novelty.
- G-62, 2026-12-27 19:33/19:35, 2026-12-29 23:41 (no head groups, per-head KV, no token positions): predictor operates strictly on the 832 individual state-head and KV-head K/V units (3,200 non-base choices).
- G-89 & 2026-12-28 21:44 (no accuracy labels in calibration): fitted and validated strictly on non-benchmark calibration texts using KL only.
- 2026-12-27 02:4x/03:23 & 2026-12-29 17:0x (width menus and caps): state {8,6,4,3,2}+PW from 8, KV {4,3,2} from 4, scored at .50 and .60 ratio caps.
- 2026-12-28 08:57 & 2026-12-29 15:1x (no heuristics, no added forgetting): all prior/noise parameters fit by empirical Bayes; no added forgetting or termination-only objective.
