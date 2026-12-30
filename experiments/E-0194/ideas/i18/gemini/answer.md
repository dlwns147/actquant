### 1. User Direction, Results, and What the Facts Omit

The user’s latest directions set the target: at a fixed runtime memory cap, dynamically and optimally shrink KV cache and recurrent state as output grows (2026-12-24), aiming for three contributions (2026-12-30 20:29): **(1)** an effective, efficient score and search for dynamic KV + state mixed precision, **(2)** an effective state quantization method under dynamic mixed precision, and **(3)** other points distinguishing our goal. The user ruled out token-position/block units (2026-12-29 23:41), head grouping (2026-12-27 19:33), eviction/pruning as the core claim (2026-12-28 07:49, 12-30 05:43), accuracy in the score (2026-12-28 21:44), task-specific forgetting (2026-12-29 15:1x), and slow judge-scored tasks (2026-12-30 19:2x); PW must be in every state codec (2026-12-28 08:28), methods must be hardware-friendly (G-97), and evaluation must go beyond maths/puzzles (2026-12-30 16:51, 19:43).

**Established by results:**
- Periodic whole-queue folding (`fill`, arm `G`, rounding once per 9 writes) cuts real-queue KL to `.783` (4K) and `.654` (8K) vs per-step rounding (`X`, r3905), speeds up state writes `29.66 -> 10.65 ms` (r3885), and lifts 720-line counters `+3.8 [2.0, 5.8]` pp (`48.7%` vs `44.9%`, form breaks `77 -> 8/100`, r3926).
- Joint `(bits, slots)` (`Q`) cuts held-end-plan KL to `.68` (4K) and `.61` (8K) vs `G` (r4017), but only `.902` (4K) and `.979` (8K) on real gradual queues (r4042), while adding `+384` tokens of reach (`facts.md` #5).
- KV price/order and state/KV exchange-rate searches are exhausted (`facts.md` #11; step 308 flat over `16×`).

**Omitted by `facts.md` from `results.jsonl`:**
- On 8K `.60` MATH+puzzles, `G` trailed `X` by `-4.5 [-9.5, 0.5]` (puzzles `-10.1 [-16.7, -3.8]`, r3918) because `fill`’s higher state fidelity delays puzzle termination (`-5.8 [-10.7, -0.9]` ended by 7,168 tokens, r3913). Thus, natural MATH+puzzles penalizes fidelity gains unless reach increases.
- Whole-state KL scales closely as `(9 / period)^0.5` across all widths 2–8 bit (`2.03–2.42` at period 2; `1.33–1.62` at period 4, r4065).

---

### 2. Cause of the Held-Plan vs. Real-Queue Gap

Three explanations compete for why `(bits, slots)` (`Q`) drops from `.68/.61` on held end plans to `.902/.979` on real gradual queues:
1. **Trajectory dilution + KV dominance (supported):** Under `fill`, 6/4/3-bit state is already cheap, so KV accounts for `74%` (4K) to `84%` (8K) of forecast total KL up to `G`’s end (`facts.md` #4). State heads only hit the 2-bit cliff—where `3b+3s` beats `2b+8s` by `8×` (`19.1` vs `158.9` m nats, r3995)—in the final few hundred tokens, and at 8K `22/40` texts end before 9,000 tokens. *Prediction:* `Q/G` should approach the held-end ratio specifically in the final tokens of texts reaching `G`’s limit. *Confirmed:* `Q/G = .78` in the last 128 tokens at 4K and `.897` on the 7 texts reaching `G`’s limit at 8K (`facts.md` #3).
2. **Bad `(bits, slots)` pricing/search (refuted):** Predicts `Q` tying plain swap `S` or underperforming its forecast. Refuted: `Q` beats `S` on held plans (`.866/.821`, r4017) and real queues (`.921/.963`, r4042), and beats its own held-plan forecast.
3. **Transition/fold bugs (refuted):** Predicts code movement or KL spikes at slot cuts. Refuted: `0` of `19.2M` checked heads moved codes between folds (r4042).

**What this makes of `(bits, slots)`:** It is a valid Target-2 state format and Target-1 action space whose real-queue fidelity gain is structurally bounded (~25–30% of state KL = ~2–10% of total KL), while its main potential answer gain is **+384 tokens of reach without eviction**. What remains unexplained is whether those +384 tokens (where KL/tok jumps `2.2–4.4×` as heads hit `2b+1s`) preserve real content or only repeat arm `M`’s failure (`.24` of uncut right lines on counters, r3756).

---

### 3. Solution and the ONE Test to Run First

**Method (exact):**
- **State codec (Target 2):** Periodic whole-queue fold (`fill`), per-head `(bits, slots) ∈ {8,6,4,3,2} × {8,3,1}` (`period = slots + 1 ∈ {9,4,2}`; `0` slots excluded by r3999/r4017). Start every head at `(8, 8)`. Fold buffered FP8 writes every `period` tokens, refit scales, quantize once, reset queue. On a cut `(b, s) -> (b', s')`, fold pending writes once if `pending >= s'`, then continue at period `s'+1`.
- **Score & search (Target 1):** One greedy marginal-cost queue over 768 state heads and 64 KV heads `(K, V)`. Price per `(head, bits, slots)` = `0.5 E[(g·e)^2]`/token from 16 calibration texts (r3999; or `price(h, b, 8)·(9/(s+1))^0.5` if running r4067/r4068 confirms `≤ 2%` loss, cutting calibration `3×` with no hand constants). When memory hits cap, lower the unit along its `(bytes, price)` Pareto frontier minimizing `Δprice / Δbytes`.

**The ONE test first:** 100 **new** 720-line interleaved counters at cap `.50` (discharging `owed.md` #1, #9; ledger bytes provisional), 4 paired arms:
1. `G` (fill, fixed 8 slots, our queue)
2. `Q` (fill, `(bits, slots) ∈ {8,3,1}`, our queue)
3. `S` (fill, fixed 8 slots + single swap `(2,8)->(3,3)`)
4. `PM-KVQ on GGA+PW 5-bit under fill` (strongest published rival given the same fill rule).

- **Kill criterion for `Q`:** `Q - G < +1.5` pp total right lines (or 95% CI includes `0`) **and** right-line rate in `Q`’s +384 extra tokens `< 0.50` of uncompressed (same bar that killed arm `M`).
- **Forecast (sourced):** Inside `G`’s reach, `Q - G ≈ +0.5 to +1.5` pp (from `Q/G` KL `.902/.979` and `4.4` pp headroom to uncut 8-bit fill `53.1%`, r3926). Past `G`’s end (+384 tokens): **unknown, measure first** (`2.2–4.4×` KL/tok vs arm `M`’s `.24`). `G` vs `PM-KVQ+GGA+PW5 (fill)`: `+6 to +11` pp (from `X`’s `+11.1` pp lead in r3584 and `G - X = +3.8` pp in r3926).
- **After outcomes:**
  - *`Q` passes:* Build physical variable-slot ring reuse (`owed.md` #2, #12, #13) and run equal-measured-peak verdicts on counters, KOR-Bench logic, and 4K/8K MATH+puzzles.
  - *`Q` fails past `G`’s end:* Drop `1`-slot tail cuts (keep `G` or `{8,3}` slots), implement physical `fill` ring memory (`owed.md` #2), and run the PACE+GGA+PM-KVQ rival (`owed.md` #8) to close the method.

---

### 4. What NOT to Do Now, Wrong Decisions, and `owed.md` Triage

- **Do NOT do now:** (a) More KV price/exchange-rate tuning (exhausted in steps 273–294, 308); (b) natural MATH+puzzles on `Q` before counters (cannot separate valid content from reach-only ending); (c) physical variable-slot ring engineering before `Q` passes the 100-counter content gate; (d) more external benchmark searches (closed by step 309).
- **Earlier decision that was wrong:** Step 317e’s `≤ .92` total-KL gate at both 4K and 8K. With KV at 84% of 8K KL and `22/40` texts ending early, a state codec cannot clear `.92` total KL on 8K even with a large state-KL win; evaluating `Q` only up to `G`’s end also ignored its +384-token reach.
- **`owed.md` triage:** `#1` (rivals under fill) and `#9` (`S` on real queues) run **now**; `#2, #12, #13` (physical ring reuse & measured peak) and `#8` (PACE+GGA+PM-KVQ rival) come **immediately after** the counter gate before any equal-memory claim; `#10` is done (r4017/r4042/r4053); `#15` is running; `#4, #5` lost their reason (step 308 flat).

---

### 5. Nearest Published Work and User Question

- **PACE** (live web) buffers writes and folds periodically, but uses static 4/8-bit allocation and fixed periods—no dynamic shrinking during generation, no joint KV+state queue, and no `(bits, slots)` byte trade.
- **GGA+PW** (`arXiv:2610.39931`, web) keeps a fixed FP8 sliding write queue and static gradient-allocated widths, re-encoding every step.
- **PM-KVQ** (`arXiv:2505.18610v2`, `near_rest.md`) and **Downshift** (`arXiv:2612.18060`, `near_rest.md`) progressively lower KV precision only, with no recurrent-state co-allocation.
- **Joint KV+state quantization** (`arXiv:2611.38968`, `near_rest.md`) uses static uniform widths per component (and 16-bit error feedback exceeding FP16 state), with no dynamic per-head allocation.

**Question for the user:** If `Q`’s +384 extra tokens fail the counter content bar—leaving `fill` (`G`) plus our joint queue near the single-request `.50`/`.60` ceiling—should we lock `fill` + joint queue (with physical memory and `fill`-matched rivals) as our method, or test a tighter cap (e.g. `.40`) where state precision dominates more?

Requirements:
- 2026-12-30 20:29 "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. 다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행": centers the next test on Target 2 (`fill` + `(bits, slots)`) and Target 1 (joint Pareto queue + `(9/P)^0.5` pricing).
- 2026-12-30 16:51 "뭘하고 잇지? 왜 수학에만 집중하지?" & 2026-12-30 19:2x "굳이? 왜 오래걸릴 만한 태스크를 쓰는거지": tests on fast, rule-graded 720-line counters first rather than maths-only or slow judge tasks.
- 2026-12-29 23:41 "토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까": keeps units at per-head state and per-head KV `(K, V)`, excluding token-position units.
- 2026-12-28 08:28 "PW는 모든 state quant 에 넣는게 아니냐고": keeps PW (`slots >= 1`) in every state arm and drops `0`-slot formats.
- 2026-12-28 15:50 "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": includes `PM-KVQ on GGA+PW 5-bit under fill` in the first test so gains are credited to our method, not rival handicap.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아" & G-97 "하드웨어 친화적이어야 됨": uses label-free gradient/law prices and defers physical ring engineering only until the content gate passes, requiring measured peak before any equal-memory claim.
