### 1. User Goal, Limits, and What the Results Show

The user's goal is dynamic, optimal joint shrinking of recurrent state and KV cache as output grows under a fixed runtime memory cap (2026-12-24), aiming at three contributions (2026-12-30): **(1)** an effective, efficient score and search for dynamic KV + state mixed precision; **(2)** an effective state quantization method under dynamic mixed precision; and **(3)** generality across hybrid architectures (2026-12-31). They ruled out heuristics, hand-set values, accuracy or non-termination in the score, token-level/eviction/grouping units, FP16 state starts, further GGA+PW+fixed-KV runs (2027-01-01), and claiming leads that merely come from rivals wasting memory (2026-12-28).

**Established:** On Qwen3.5-4B main tasks (MATH + ZebraLogic), our cuts on the rivals' plain nearest+PW code (`Op`) beat PM-KVQ on fixed 8-bit and GGA+PW 4/5/6-bit states at `.50` (`4K: 63.2 vs 50.0`; `8K: 55.8 vs 48.2`), but `reach376.py` shows the entire lead over the 5-bit form (`H`) is longer reach (`-0.2` at 4K, `+0.8` at 8K inside `H`'s limit). At `.60` (no full-memory stops at 8K/16K), `Op` ties `H` (`72.5 vs 74.5` at 4K; `66.5 vs 65.8` at 8K). Ended texts are 95–100% right in every non-collapsed arm.

**Left out of `facts.md` (from `results.jsonl`):**
- In `r4976` (8K `.60`), `X - Op` splits `-9.3 [-15.8, -2.9]` on maths and `+6.9 [1.7, 12.1]` on puzzles, proving our custom state code (`X`) actively hurt maths; `step 376` retired it (`+0.44` pooled).
- In `r4386` (Falcon-H1R-7B), our stored-path price (`SP`) is already at the ceiling of exact-prefix single-head prices (`M2/SP = .980`, `MJ/SP = .999`), beating GGA in KL (`r4340` `.709`; `r4925` `.835`), yet on Qwen counters KL ties GGA (`1.001`, `r4351`) and answers tie (`W - G = +0.41`, `r4334`).
- In `r4432` (Qwen counters `.50`, 300 texts), *all* cuts combined cost only `+1.72 [0.93, 2.49]` lines, while starting codes cost `+1.69 [0.18, 3.12]`.
- On Falcon-H1R (`r4398`, `r4419`), 70.8% of total queue KL comes from the uncut 8-bit state (97% RTN buildup, cured by stochastic rounding, `r4495`, `r4721`), whereas on Qwen (`r4947`), stochastic rounding is 1.6×–26× worse than nearest.

**Unexplained:** Neither an order-free dynamic queue nor GGA's order inside our dynamic queue has been measured in the main table with the plain code.

---

### 2. Cause of What Stands in the Way

Three explanations compete for why Contribution 1 shows no lead over 5-bit `H` at `.60` and only a reach lead at `.50`:
- **H1 (Task saturation + dynamic floor dominates):** Letting the state drop to 2-bit frees ~8.8 MB (extending reach), while the *order* of cuts moves KL by 10–30% but accuracy by <1–2 pts because ended texts are already 95–100% right. Predicts an order-free dynamic queue with the same 2-bit floor will match `Op` within ~1–2 pts at `.50` and `.60`.
- **H2 (Exact-prefix pricing misses lowered-state interactions or length inflation):** Predicts `Op` beats an order-free queue by ≥3 pts, and a lowered-prefix score (`owed 25`) would beat `Op` further.
- **H3 (Gradient order suffices on Qwen, stored-path helps only Mamba-2):** Predicts `Op` beats an order-free queue on Qwen but ties GGA-order (`GGAQ`), while `SP` beats `GGAQ` on Falcon-H1R.

**Best supported:** **H1** on Qwen (supported by `room50.py` showing +20% memory adds `-3.2` to `+5.2` pts inside `H`'s `.50` reach, `r4432`'s `+1.72` total cut loss, and `r4334`'s `+0.41` head-order null).

For **Contribution 2**, `step 380` failed at Qwen 3/2-bit every-write (`predicted 0.000`, `measured 25.9 / 12.9`) because a first-order price has no ceiling when single heads run away under RTN. Worse, a gradient proxy predicting {nearest, stochastic} cannot beat always-nearest on Qwen+Nemotron (9/11 vs 11/11) and is strictly dominated by direct calibration KL (exact, 16/16, no gradients, covers read-shaped rounding).

---

### 3. What Follows: M, U, Owed Work, and the ONE Test to Run First

Set **$M = 3.0$ pp** on main tasks (`2.0` lines on counters). On Qwen counters `.50`, `results.jsonl` (`r4432`, 300 texts) gives $U = 2.49$ lines (upper 95% CI of `C8 - G = +1.72 [0.93, 2.49]`, all cuts removed), so $U < M$ closes cut-ordering for counters content. On Qwen main tasks, true $U$ for allocation quality is **unknown** (no uncompressed row on these items; `room50.py` uses `.60` not uncompressed); per `gap.md`, measure whether the score itself beats a score-free dynamic queue before designing any new score.

**ONE test to run first (Qwen3.5-4B, W4 AWQ, exact prompt, plain nearest+PW every-write state, KIVI+rotation g128 KV, 200 items × 2 seeds at 8K `.50` and 8K `.60`, plus 100 counters at `.50`):**
Compare `Op` (on file: `55.8`, `66.5`, `45.4`) against two new arms with identical codec, ledger cap, and 2-bit floor (zero tuned constants):
1. **`UnifQ` (order-free dynamic queue):** One fixed random permutation of the 768 state heads + 64 KV (layer×head×K/V) units. Whenever memory is full, lower the next unit in the widest remaining tier (tier 1: state 8→6 / KV 4→3; tier 2: state 6→4; tier 3: state 4→3 / KV 3→2; tier 4: state 3→2). Same floor and reach as `Op`, zero score.
2. **`GGAQ` (GGA head order in `Op`'s queue):** At every state-cut event of `Op`, lower the cheapest head by GGA's published `calib152` Eq. 8 cost instead of `SP`, keeping KV cuts and byte trajectory matched to `Op`.

**Kill rule and branches (paired 95% CI):**
- **Upper CI of `Op - UnifQ` < 3.0 pp on 8K `.50`/`.60` AND < 2.0 lines on counters:** Kills static cut-ordering as an answer lever on Qwen. Stop score tuning; focus Contribution 1 on equal-measured-peak dynamic serving + cross-architecture generality, or change regime with the user.
- **`Op - UnifQ` ≥ 3.0 pp (CI > 0) and `Op - GGAQ` upper CI < 3.0 pp:** Scoring works, but GGA suffices on Qwen; run coupled-fork answers (`owed 33`) on Falcon-H1R-7B where `SP/G2 = .709`.
- **`Op - GGAQ` ≥ 3.0 pp (CI > 0):** `SP` wins in answers; finish 4K/8K/16K table and measure physical peak (`owed 2`).

**`owed.md` triage:** `owed 66` (16K `.50` reach split) runs as `r5033` finishes; `owed 2` (physical peak), `owed 22` (read QBitDelta whole), and `owed 43` (original baseline code checks) must precede claims, not this diagnostic. `owed 1, 5, 25, 44, 46, 48, 53, 63, 65` have lost their reason (retired write rule/code, or dominated by direct calibration KL).

---

### 4. What NOT to Do Now and Earlier Decisions That Lost Their Reason

- **Do NOT** expand `step 380` into a 3-way rounding predictor (`owed 65`) or run more rounding grids (`owed 53`): direct calibration KL over {nearest, stochastic, RSR} on 8 calibration texts is cheaper, exact, and needs no gradient formula.
- **Do NOT** run uncoupled Falcon-H1R answer sweeps (`r4377` needs ~22 seeds/side for 3 pts) or invent another static score before `UnifQ`/`GGAQ` resolves whether scoring beats uniform dynamic lowering.
- **Wrong earlier decision:** `decided.md` (2027-01-01 02:07) prioritized a first-order rounding predictor that loses to always-nearest on unseen cells and to direct calibration KL everywhere; likewise, building the entire main table against static-state rivals without `UnifQ` hid whether the score itself mattered.

---

### 5. Direct Answers, Prior Work, and Question for the User

- **Contribution 1:** Test `UnifQ` and `GGAQ` against `Op` first; do not tune the score until it beats a score-free dynamic queue.
- **Contribution 2:** Close the rounding predictor. Only reopen Contribution 2 for a *new* hardware-friendly codec (e.g., shrinking the 2-bit floor's 2,112 B/head metadata+queue to extend reach, or testing dither-free `RSR` on Mamba-2 hybrids).
- **Nearest published work (`near.md` + web):** **PM-KVQ** (`2505.18610`) shrinks KV progressively under a cap but ignores recurrent state; **Joint KV+State** (`2611.38968`) uses uniform static widths and 16-bit error feedback without dynamic per-head lowering; **GGA+PW** (`2610.39931`) and **QBitDelta** (`rs-12098009`) allocate static state widths only; **LoReS** (`2611.01864`) already shows stochastic vs nearest flips by mixer/width (Table 6) without dynamic KV+state lowering; **Downshift** (`2612.18060`) demotes KV only.
- **Strongest existing method on file:** PM-KVQ on a fixed 5-bit GGA+PW state (`H`/`E`), which is already in our main comparison (with LoReS's stochastic rounding tested on Falcon-H1R).

**Question for the user:** Since ended texts on MATH and ZebraLogic are already 95–100% right at .50 and .60 (so almost all accuracy loss is hitting the memory wall), should we measure an uncompressed reference row and test a tighter cap or harder content-sensitive task, or treat longer reach at equal measured peak memory as the primary win?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): `UnifQ` and `GGAQ` test dynamic state+KV lowering under the fixed cap.
- 2026-12-28 ("우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): `UnifQ` isolates whether our score beats memory-utilization/reach alone.
- 2026-12-30 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. 다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점"): directly tests Contribution 1's score lever and retires Contribution 2's dominated rounding predictor.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): routes `SP` vs `GGAQ` to Falcon-H1R-7B coupled forks if Qwen shows GGA suffices.
- 2027-01-01 ("GGA+PW + KV 고정 배분 는 재지 마셈"): excludes static GGA+PW+KV from all new runs.
