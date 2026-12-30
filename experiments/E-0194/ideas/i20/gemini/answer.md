### 1. User Goals, Limits, and What the Records Leave Out
The user’s current goal is fixed runtime memory where recurrent state and KV cache shrink dynamically as output grows (2026-12-24), aiming at three contributions: (1) an effective, efficient score and search for joint dynamic KV+state mixed precision, (2) a state quantizer for falling widths, and (3) other points distinct to this goal (2026-12-30), holding for **hybrid models in general** (2026-12-31). The user explicitly ruled out accuracy labels in the score (G-89, 12-28), added forgetting or non-ending as an allocation criterion (12-28, 12-29), token-position units (12-29), head grouping (12-27), hand-set heuristics (12-28), and claiming credit for rivals’ poor memory utilization (12-28). On 12-31, the user asked why our score still fails to beat existing ones (GGA).

The results establish that our joint queue `J` beats PM-KVQ on GGA+PW state and static GGA+PW in KL on both Mamba-2 hybrids (Nemotron-3-Nano-4B .19/.44; Falcon-H1-Tiny-R .30) with near-additive state/KV cuts (±5%), **but** substituting GGA’s published head cost (`G2`) ties `J` (G2/J = 1.02, 1.05, .99).

What `facts.md` omits from `results.jsonl`:
- **Headroom differs by architecture:** on Qwen3.5-4B, state cuts were only 17.7% (4K) and 9.6% (8K) of `G`’s queue KL (`r4095`), capping any state-score gain. On Nemotron, state cuts carry **47.7% (.50) and 73% (.60)** of `J`’s KL (`r4150`, `r4174`). Yet no oracle ceiling (a real queue using measured single-cut KL) has been measured on Nemotron.
- **BF16 floor:** `r4168` showed cheap heads hit a BF16 rounding floor, so their true single-cut KL and rank are unmeasured outside 8 FP32 heads (closed-loop on only 1 text).

### 2. Root Cause (Question A)
Three competing explanations for why our head score ties GGA (rank .73 vs .98 ceiling, 34–44× size errors):
- **H1 (Closed-loop vs. open-loop residual + fold correlation — best supported):** Both our price `J` and GGA Eq. 8 price the **open-loop** snapshot residual $\delta_k^{\text{open}} = Q(S_k^{\text{exact}}) - S_k^{\text{exact}}$ and sum squared fold effects independently. Fact 4 proves both assumptions fail: (a) open-loop fold errors are positively correlated (square-of-sum fixes open-loop KL within 1.6× on 6/8 heads); (b) in closed loop, the stored state $\hat{S}_k$ is already near the grid, so old rounding error is not re-made. Closed-loop KL drops below open-loop by **1.4× to 2,900×** depending on head: `(5,71)` is dearer than `(7,51)` open-loop (.041 vs .023) yet **500× cheaper** closed-loop (.000014 vs .0074); `(12,36)` is 3× dearer open-loop yet 13× cheaper closed-loop. Because `J` and GGA share the same open-loop residual, they correlate at .97–.99 and make the same rank inversions. *Prediction:* pricing the exact closed-loop readout error with summed-before-squared adjoints removes the 10–44× mispricing and raises single-cut Spearman from .73 to $\ge .90$.
- **H2 (Nonlinear saturation):** Even with closed-loop error, first-order linearization fails on large-error heads (Fact 4a: 2/8 heads drop 8–13× from $a=.25$ to $1$). *Prediction:* closed-loop first-order still overshoots `(1,7)` by $>3\times$ and stalls rank $< .85$. (Note: `(1,7)` is 27× dearer than the next head even closed-loop, so saturation rarely flips cut order.)
- **H3 (No queue headroom):** Even a .95+ score won’t move real-queue KL by $\ge 10\%$ because top heads already stay high-bit. *Prediction:* an oracle queue using measured single-cut KL gives $\text{Oracle}/J > 0.90$.

### 3. Solution, One First Test, and Basis Choice (Questions A, B, C)
**Closed-loop readout Fisher score ($\widehat{\text{KL}}_{\text{CL}}$):** On calibration texts, run $M=8$ clean backward passes of $L^{(m)} = \sum_{t=1}^T \log p_t(\tilde{z}_t^{(m)})$ with independent model draws $\tilde{z}_t^{(m)} \sim p_t$, saving each head’s readout gradient $g_s^{(h,m)} = \partial L^{(m)} / \partial y_s^{(h)}$ (shape $[T, d_{\text{head}}]$; zero tuned constants; exact Hutchinson Fisher identity since $\mathbb{E}[\nabla \log p_t(\tilde{z}_t)]=0$). For each head $h$, width $w$, and basis $b \in \{\text{native}, \text{rotated}\}$ (fixed random-sign Hadamard on the key/read axis, zero extra state bytes), run the cheap standalone 1-head closed-loop recurrence on saved clean inputs to get $\Delta y_s^{(h,w,b)} = \hat{y}_s^{(h,w,b)} - y_s^{(h,\text{exact})}$, and score:
$$\widehat{\text{KL}}_{\text{CL}}(h, w, b) = \frac{1}{2TM}\sum_{m=1}^M \left(\sum_{s=1}^T \langle g_s^{(h,m)}, \Delta y_s^{(h,w,b)} \rangle\right)^2.$$
This automatically sums before squaring, captures closed-loop grid locking and scale feedback, uses the exact same nats/token unit as KV (computed with the same $L^{(m)}$), and works identically on Mamba-2, GDN, or any linear recurrence.

**Basis choice (Question C):** Yes—choose $b_h \in \{\text{native}, \text{rotated}\}$ **per head** once offline (1 bit/head, zero runtime re-rotation) by minimizing $\widehat{\text{KL}}_{\text{CL}}(h, w, b)$ at the head’s cut widths (e.g., 4/3/2-bit mean). This unifies Nemotron (where rotation helps .35–.58×) and Qwen3.5-4B (where global rotation hurts 2.2–6.3×) under one general hybrid rule.

**ONE first test (Question B):** On Nemotron-3-Nano-4B (FP32, 8 unseen 4K texts, fold-once-in-9, cap .50 and .60):
- **Arms:** (1) `J` (current open-loop), (2) `G2` (GGA cost), (3) `CL` ($\widehat{\text{KL}}_{\text{CL}}$, native basis), (4) `CL+B` ($\widehat{\text{KL}}_{\text{CL}}$ + per-head basis), (5) **Ceiling** `Oracle` (real queue built from measured FP32 single-cut KL per head on set B texts, native basis; plus `Oracle+B`). Also report FP32 single-cut Spearman across the 64 heads.
- **Forecast:** `CL` rank $.88$–$.95$ (from Fact 4b + .98 split-half ceiling); `CL/J` $\approx .75$–$.88$ at .60 (state = 73% of KL); `CL+B/J` $\approx .45$–$.65$ (from `r4157` rotation .35–.58×).
- **Kill bar:** `CL` killed if single-cut rank $< .85$ OR `CL/J > 0.92` when `Oracle/J <= 0.85`; per-head basis killed if `CL+B / min(all-native, all-rotated) > 0.95` on Nemotron or if it worsens Qwen3.5-4B (`> 1.00` vs native).
- **Next:** If `CL` passes, verify `CL` and `CL+B` on Qwen3.5-4B and Falcon-H1-Tiny-R (including 8K), then run answers. If `Oracle/J > 0.90`, state head ordering has no room left—pivot Contribution 1 to KV/state timing or per-head basis/codec (Contribution 2). If `CL` fails while `Oracle/J <= 0.85`, diagnose H2 (saturation) on the discordant heads.

### 4. What Not to Do Now, Wrong Decisions, and Owed Items
- **Wait on Nemotron answers (Question D):** Do not run full Nemotron answer arms (`J`, PM-KVQ, static) before the 1–2 GPU-h `CL`/`Oracle` KL test; `J` ties GGA, Nemotron’s engine peak is still worst-case pooled (`r4177`), and winning `CL+B` would force re-running answers.
- **Earlier decisions to revise:** Running single-cut KL in BF16 (`r4168`) created a floor artefact; testing rotation only globally (`r4175`) hid per-head basis selection.
- **Owed items:** Owed 21 (FP32 single-cut check) and Owed 20’s rotation part are folded into the first test. Owed 1, 2, 5, 8, 12, 13, 19 have lost priority (`(bits, slots)` retired for content in `r4072`; fold-once-in-9 is already the common codec).

### 5. Nearest Published Work and User Question
- **GGA+PW (`2610.39931`):** Uses open-loop exact-state snapshot residuals and diagonal squared gradients; does not model closed-loop grid locking, cross-fold correlation, or joint dynamic KV+state lowering.
- **ReplaySSM (`2610.13778`):** Introduces periodic fold/checkpoint + input ring buffer on Mamba-2/GDN (our fold-once-in-9 codec is not novel); has no mixed-precision head score or dynamic KV+state queue.
- **LinQuant / LoReS / Quamba2 (`PMLR:267/chiang25a`):** Apply Hadamard rotations globally to SSM/linear-attention operands; none chooses native vs. rotated basis **per head** via a closed-loop Fisher score across both Mamba-2 and GDN.
- **Closed-Form Fisher (`2611.35589`):** Block-diagonal weight Fisher; no closed-loop recurrent trajectory error.

**Question for the user:** Should we relax the uncompressed task gate slightly to evaluate answers on Falcon-H1R-7B (70.6% ZebraLogic, 78% ending by 16K) alongside Nemotron-3-Nano-4B (40.4%), since no other small non-GDN hybrid passes the current gate?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): met by keeping one joint dynamic KV+state queue in a shared nats/token unit.
- 2026-12-28 ("정답률을 직접 사용하는방법이잖아"): met; $\widehat{\text{KL}}_{\text{CL}}$ uses only model-drawn labels on calibration text, zero accuracy labels.
- 2026-12-28 ("우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): met by holding Nemotron answers on `J` and testing `CL`/`CL+B` against `G2` and `Oracle` first.
- 2026-12-29 ("토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까") & 2026-12-27 ("계속 뭔가를 묶으려고 하는데"): met; units remain single state heads and single KV heads, no token positions or groups.
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"): met by targeting Contribution 1 ($\widehat{\text{KL}}_{\text{CL}}$) and Contribution 2 (per-head basis selection) in one test.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): met by deriving an architecture-agnostic readout-error score and per-head basis rule tested on Mamba-2 and GDN.
- 2026-12-31 ("그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?"): met by diagnosing the shared open-loop/independence error with GGA and testing the closed-loop fix alongside an oracle ceiling.
