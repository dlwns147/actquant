### 1. User's Goal, Exclusions, and What the Results Show

The user's latest direction (2026-12-30) targets three contributions under a fixed runtime memory limit as tokens grow: (1) an effective, efficient score and search for dynamic KV + state mixed precision; (2) an effective quantization method for the recurrent state under dynamic mixed precision; and (3) other points that distinguish this goal. They ruled out token-position/block methods, grouping, pruning/eviction, right answers in the score, hand-set heuristics, and task-specific forgetting, and require hardware-friendly methods that beat `X` itself (not only weak static baselines) across general long-output tasks (maths, puzzles, KOR logic, counters).

**Established:** Replacing per-token re-rounding (`each`) with periodic folding (`fill`, 1 rounding per 9 writes, same bytes) cuts state KL to `0.48x` (4K), `0.42x` (8K), and `0.33x` (16K), speeds state writes `2.8x` (`29.66 -> 10.65 ms/step`), improves 720 counters (`+3.8 [2.0, 5.8]`, form kept `92/100` vs `23/100`), and trends `+2.9` on KOR logic. On maths/puzzles N8 (`G - X = -3.5 / -4.5`), accuracy among texts where both end is identical (`97.1 / 97.1`); the gap is solely `fill` stopping later because it is closer to the uncompressed state. Under `fill`, gradient prices match measured KL at 6/4/3 bit (`0.90–0.97x`), while 2 bit jumps `19x` (`12.5 -> 237` m nats, `1.49x` above price).

**Left out of `facts.md` (from `results.jsonl`):**
- **Step 204 (`r3075`):** At 8 bit, removing the FP8 queue (`K = 0`) *lowers* read error to `0.65–0.83x` of `K = 8` while freeing `2,112 B/head` (`1.62 MB` total—more than dropping all 768 heads `3 -> 2` bit, `0.98 MB`), cutting forecast damage `15–24%`.
- **Step 299 (`r3857`):** `fill` cuts KL `16x` at 4 bit (`0.062x`) and `3.8x` at 3 bit (`0.263x`), but only `1.49x` at 2 bit (`0.671x`, still with quad dither on).
- **Step 219 (`r3252`):** Fast heads (half-life `0.7–15` tokens) tolerate 2 bit with near-zero harm; slow heads (`80–784` tokens) carry the 2-bit damage.

---

### 2. Cause of What Stands in the Way

Three explanations compete for why `fill` still hits a 19x 2-bit cliff and stalls `32–40%` of texts at the `.50` memory wall:

- **H1 — Width–period mismatch under fixed `K = 8` (best supported):** Under `fill` with fold period $P_h = K_h + 1$, steady-state error variance is $V_h(b_h, K_h) \approx \frac{\sigma_Q^2(b_h)}{1 - \bar{\alpha}_h^{2P_h}} + \sigma_q^2(K_h)$. Fixing $K_h = 8$ wastes `1.62 MB` on 8/6-bit heads (where $\sigma_Q^2 \approx 0$ and FP8 queue noise $\sigma_q^2$ hurts) and on fast heads ($\bar{\alpha}_h \le 0.7$, where $1 - \bar{\alpha}_h^2 \approx 1 - \bar{\alpha}_h^{18}$). This forces slow heads onto the 2-bit cliff instead of giving them larger $P_h$, and caps the `.50` wall `1.62 MB` (~350 2-bit KV tokens) too early. *Predicts:* joint $(b_h, K_h)$ cuts `fill` KL by `>= 15%` and extends `.50` reach by `200–350` tokens.
- **H2 — 2-bit dither floor under `fill`:** Folding 9 writes already overcomes the 2-bit dead zone, so quad dither adds unnecessary $\Delta^2/3$ variance and drives slow-head scale collapse (`0.27x`). *Predicts:* nearest rounding at 2 bit beats quad dither under `fill` even at fixed `K = 8`.
- **H3 — Scale feedback at width drop:** Refitting scales from noisy low-bit states inflates/collapses scales regardless of $P_h$. *Predicts:* raising `K` from 8 to 16 fails to cut 2-bit KL near `1/2`.

---

### 3. Solution, Joint Score/Search, and First Test

**Method — Dynamic Period-Width Fill (DPF):**
Each state head $h$ selects a pair $m = (b_h, K_h) \in \{8, 6, 4, 3, 2\} \times \{0, 4, 8, 16\}$, starting at `(8, 0)` (`16,896 B/head`, `12.98 MB` total).
- *Codec step:* If $K_h = 0$, compute $S_t = A_t S_{t-1} + u_t$ in FP32 and quantize to $b_h$. If $K_h > 0$, append FP8 $(k_t, v_t, \alpha_t, \beta_t)$ (`264 B`) to head $h$'s ring in the shared page pool; every $P_h = K_h + 1$ writes, fold all $P_h$ writes in FP32 into decoded $\hat{S}_h$, refit row/col scales, quantize once to $b_h$, and empty the ring.
- *Width/period transition:* When stepping $(b, K) \to (b', K')$, fold pending ring entries in FP32, re-quantize to $b'$, and resize the ring to $K'$ (bytes: $B_h(b, K) = B_{\text{mat}}(b) + 264 K$, where $B_{\text{mat}} = \{16896, 12800, 8704, 6656, 5376\}$ B from the existing hardware layout). Only 4 ring sizes exist, preserving `fill`'s `2.8x` write speedup.

**How Score + Search (1) Decide It:**
- Measure per-head steady-state `fill` price $D_h(b, K)$ in the same `KL/token` unit as KV (one calibration gradient pass + forward-only readout error over the 4 $K$ values; also test analytical scaling $D_h(b, K) = D_h(b, 8)\frac{1-\bar{\alpha}_h^{18}}{1-\bar{\alpha}_h^{2(K+1)}}$).
- For each head $h$, take the **lower convex hull** of $(B_h(m), D_h(m))$ from `(8, 0)`, pruning dominated pairs and yielding strictly increasing marginal costs $\lambda_h(j) = \Delta D_h / (-\Delta B_h)$.
- Merge all state-head hull steps and all 64 KV-head steps ($\lambda_u(L) = \Delta D_u / (L \cdot \Delta B_{\text{tok}})$) into **one** greedy priority queue; whenever memory fills, execute the minimum-$\lambda$ step. Zero hand-set constants.

**ONE Test to Run First (< 2 GPU-h):**
- *Arms* (16 held-out calibration texts, exact-state reference, real N4 and N8 `.50` gradual queues at equal cap): (1) `G` (`fill`, fixed `K=8`, 2-bit dither); (2) `G-nodith` (`fill`, fixed `K=8`, 2-bit nearest); (3) `DPF` (2D hull with best 2-bit rounding from arm 2); (4) `DPF-analytic` (closed-form $K$ scaling).
- *Kill bar:* `DPF / G >= 0.85` in summed KL to exact state at N4/N8 `.50`, OR `.50` reach gain `< 128` tokens.
- *Forecast:* `DPF / G = 0.60–0.75` (from Step 204's `15–24%` gain at 8-bit `K=0` plus avoiding slow-head 2-bit) and `+200–350` tokens reach (`1.62 MB` freed on fast/2-bit queues); `G-nodith` unknown, measure first.
- *After pass:* score `DPF` vs `G`, `X`, and `fill`-matched rivals on 720 counters `.50`, KOR logic `.50`, and N8 `.50` maths/puzzles with measured peak memory. *After kill:* test H3 (variance-debiased scale refit at fold time) if 2-bit still exceeds linear price by `1.49x`.

---

### 4. What Not to Do Now, Wrong Decisions, and `owed.md`

- **Do not run now:** Step 308 (KV/state exchange-rate sweeps on counters: Step 273 already showed KV reweighting fails there and Step 300e showed `fill` prices are calibrated at 6/4/3 bit), further task search, write-correction `(b, c)` tuning, or pruning/forgetting.
- **Wrong earlier decision:** Generalizing Step 207's failure (`V`, varying `K` under `each`) to dismiss adaptive `K` under `fill`—only under `fill` does `K` control re-encoding frequency. Running Step 308 ahead of fixing the state quantizer also lags the user's 12-30 priority on contribution (2).
- **`owed.md` triage:** `#1` (rivals under `fill`), `#2` (engine peak freeing old queue/ring), and `#5` (new counter texts) must run **after** the cheap KL test and **before** crediting `DPF` over rivals. `#3`, `#6`, `#7` stay as parallel evaluation checks. `#4` loses its reason with Step 308 deferred.

---

### 5. Specific Question, Nearest Prior Work, and User Question

DPF is specifically built for falling widths: high-width heads drop the queue (`K=0`) to save bytes and avoid FP8 queue noise, while low-width slow heads keep/expand `K` to divide re-rounding variance by $1-\bar{\alpha}_h^{2(K+1)}$; per-head lower convex hulls feed `(b_h, K_h)` directly into the joint KV+state marginal-KL-per-byte queue.

**Nearest published work:** **PACE** (arXiv:2610.29545) uses periodic rounding with static 4/8-bit heads and a fixed period; **LeapQuant** (arXiv:2609.38166) uses per-window quantization and compensator tokens at static 8 bit; **BDR+LRB** (arXiv:2610.15709) and **GGA+PW** (arXiv:2610.39931) use static widths and fixed queues; **PM-KVQ** (arXiv:2505.18610) handles progressive KV only. None couples a dynamically falling state width to an adaptive per-head fold period `(b_h, K_h)` inside a joint KV+state convex-hull allocator.

**Question for the user:** May our dynamic state quantizer start at `(8-bit, K=0)` and lower `K` to `0` on fast heads at tight caps (lowering minimum state bytes from `7,488 B` to `5,376 B/head`), or must the 8-slot PW queue stay fixed in every arm?

Requirements:
- 2026-12-30 20:29 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. 다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점"): met by DPF for (2) unified with per-head convex-hull marginal-KL search for (1).
- 2026-12-28 08:41 ("state mixed precision 쪽에서 비트를 점차 낮출떄 어떤 발견이 있고 이를 어떻게 처리하냐가 중요한 발견이고 기여점인데"): met by coupling fold period $K_h$ to falling width $b_h$ and head decay $\bar{\alpha}_h$.
- 2026-12-28 15:50 ("지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): met by testing DPF directly against `G` and `X` at equal cap, and requiring `fill`-matched rivals (`owed.md` #1).
- 2026-12-19 23:3x ("같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"): met by 4 discrete ring sizes in the existing page pool, preserving `fill`'s `2.8x` write speedup.
- 2026-12-28 21:44 ("정답률을 직접 사용하는방법이잖아"): met by using calibration gradient-KL prices only, never accuracy.
- 2026-12-29 15:1x ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고"): met by excluding added forgetting and judging on counters, KOR logic, and maths/puzzles.
- 2026-12-29 23:41 ("토큰 단위는 지금 규려할게 아니라니까"): met by keeping units strictly at state head and KV head K/V.
- 2026-12-28 08:28 ("PW는 모든 state quant 에 넣는게 아니냐고"): respected by flagging `K=0` as an explicit scope question for the user.
