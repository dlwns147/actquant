### 1. User Goals, Exclusions, and What the Results Show

The user wants a principled, label-free score and allocation method that gradually lowers per-head recurrent state (8/6/4/3/2 bit + PW queue, starting at 8) and per-head KV cache (4/3/2 bit, starting at 4) as output grows under a fixed memory cap (`.50`, `.60` of uncut start at target length). The contribution must be **how** state vs. KV cuts are decided, tested on long outputs beyond maths.

Ruled out or doubted: using accuracy in the score; crediting forgetting/early stopping unless general with its tradeoff weighed; forced cutoffs; head grouping; token-position/KV-block units; pruning/eviction as the claim; moving to 9B before solving the root cause; and non-settled baseline variants.

**Established:** On MATH/ZebraLogic, finished texts are 95–100% right in every arm; step 305a shows `fill` (`G`, rounding once per 9 writes) cuts KL by 35% yet *loses* (-3.5 at `.50`, -4.5 at `.60`) because cleaner state delays `</think>`. On 720-line counters (step 305b), `G - X = +3.8 [2.0, 5.8]`, mostly from keeping format (8 vs. 77/100 broken), leaving `+4.4 [2.9, 5.8]` between uncut 8-bit `fill` and `G`. In step 306 stage 1, no published task passes with thinking on at 16K.

**Left out of `facts.md` (in `results.jsonl`):**
- **Step 257:** Even `X` at `.80` evaluated at the `.50`/`.60` reach wall gains only `+1.5/+3.2/-3.2` (`.50`) and `+1.0/+1.5/-1.2` (`.60`)—MATH/ZebraLogic has ~0 content headroom within reach.
- **Step 294:** Direct search over 42–80 gradual queues at N4 `.50` found no queue 3% below `X` in mean KL (best `.991 [.974, 1.009]`), though *state dearer* and *KV K-2bit dearer* were the only Holm-significant directions.
- **Step 300a:** Under each-write rounding (`X`), gradient prices underpredict 4-bit state KL by 5.3× (14 vs. 75 m nats) and 3-bit by 1.9× (26 vs. 49); under `fill`, they match 6/4/3-bit whole-state KL to `0.90–0.97×` (2-bit still `1.49×`).
- **Steps 273 & 274A:** On 420 counters (`.50`), making KV 4–8× dearer (cutting state earlier) hurts recall (+1.07, +2.20 errors/100), while 0.25× is flat (-0.15); on recall tokens, 32 K units carry 75% of KV2 recall KL vs. 25% for V.

---

### 2. Root Cause of What Stands in the Way

Two coupled bottlenecks block progress:

1. **Evaluation bottleneck:** Competing causes for steps 305a and 306 are **(E1) unconstrained thinking on 4B is stopping-dominated** (LCB 100% of ended right, GPQA 90%, MATH/Zebra 97%; cleaner state delays `</think>`) vs. **(E2) 4B capability ceiling**. Both act, with **E1 primary**. E1 predicts published long-output tasks with **thinking off** (where the 4K–16K output is the artifact itself) will pass the ≥85% ending gate and expose content loss under compression; E2 predicts failure even with thinking off.
2. **Score bottleneck (state vs. KV):** Three accounts compete for why `X`'s unweighted next-token Fisher (`0.5 E[(g·Δx)²] / ΔB`, rank corr `.97–.99` with GGA) has not been beaten:
   - **(C1) Each-write nonlinearity + token-mix misweighting:** Each-write rounding miscalibrates state vs. KV by 2–5× (step 300a), and unweighted Fisher averages over ~90% locally predictable tokens (state-dominated) while drowning out rare long-range self-reference tokens where KV carries >93% of fact recall (step 137) and K carries 75% of recall KL (step 274A).
   - **(C2) Instantaneous `d_u / ΔB_u(t)` misses KV growth-rate relief:** *Refuted.* By KKT for flat damage rates, moving a KV cut $t_k$ earlier by $dt$ shifts memory only on $[t_k-dt, t_k]$ by $c_k t_k$, so `d_u / ΔB_u(t)` is already optimal (matching steps 157b/161).
   - **(C3) `X` is already near-optimal on all-token KL:** Supported on prose KL (step 294), but predicts reweighting calibration tokens for long-range KV reads will not improve content accuracy. **C1 is best supported** and predicts it will.

---

### 3. What Follows: Method and First Test

**Method (`fill + LRAF`):**
- Keep `fill` (re-encode state once per PW flush = 9 writes; period fixed by the published 8-slot PW queue, zero new constants; restores 6/4/3-bit state-vs-KV Fisher calibration to `0.90–0.97×`).
- Replace unweighted Fisher with **Long-Range Attention-Weighted Fisher (`LRAF`)** on the same 32 calibration texts (no labels): for each token $t$, compute mean attention mass reading *quantized* past KV beyond the exact recent window $W = 128$ (fixed by KIVI/engine, zero tuned constants):
  $$w_t = \frac{1}{L_{\text{attn}} H_q}\sum_{\ell,q}\sum_{j < t - 128} A_{\ell,q}(t,j), \qquad d_u^{\text{LRAF}} = \frac{\sum_t w_t\, d_{u,t}}{\sum_t w_t}$$
  where $d_{u,t} = \frac{1}{2}(g_{u,t}\cdot\Delta x_{u,t})^2$ is `G`'s closed-loop `fill` gradient cost. Both state and KV units stay in the same nat²/token unit, priced on tokens that actually read stored long-range context.

**ONE test to run first (~2 GPU-h):**
- **Pre-check (15 min):** Compute `LRAF` prices on the 32 calibration texts and measure its KV-to-state price ratio shift vs. `G`. If the shift is `< 1.3×`, stop before generation and change the score.
- **Arms** (on 720 counters at `.50`, 100 texts—plus the gated published task from §5(1) at `.50`/`.60`—all using `fill`): (1) `G` (unweighted `fill`, 48.7% on file), (2) `LRAF`, (3) `G-swap` (`G`'s within-axis rankings with only the global KV/state ratio matched to `LRAF`), (4) settled `PM-KVQ` on GGA+PW 5-bit.
- **Kill bar:** `LRAF - G < +2.0` pp or 95% CI upper `< +3.0` pp (or recall-error reduction `< 1.0`/100 lines).
- **Forecast:** Unknown—measure the calibration KV/state shift first (step 273 bounds pure global shifts to ≤1–2 pp on 420 counters, so a win requires per-head K/state re-ordering).
- **Branches:** If `LRAF` beats `G` and `G-swap`, run full settled baselines on the chosen published task; if `G-swap` ties `LRAF`, the gain is global calibration only; if `LRAF` is killed, replace linear Fisher at 2-bit with exact finite-step single-unit KL under `fill` (targeting the `1.49×` 2-bit error in step 300a).

---

### 4. What Not to Do Now, and Wrong Earlier Decision

- **Do NOT do now:** More MATH/ZebraLogic (or thinking-on LCB/GPQA) comparisons for fidelity/score gains (0 content headroom, stopping confound); PM-KVQ under `fill` (violates settled-baseline rule until our score wins); more surrogate/direct search over unweighted mean KL (dead at `.991`, step 294); 9B or token-position work.
- **Wrong earlier decision (`decided.md`, 12-30 16:55, Step 305):** Gating `G` primarily on N8 `.50`/`.60` MATH/ZebraLogic after step 257 showed zero content headroom inside reach and steps 1d/135 showed cleaner state delays closing—guaranteeing `NO ANSWERS` despite a 35% KL cut and 77→8% drop in broken counter format.

---

### 5. Specific Questions, Nearest Prior Work, and User Question

1. **Published content-retention evaluation (4B, needs own old output):**
   - **LongGenBench (Wu et al., arXiv:2410.04199, ICLR 2025)** — *Diary, Menu, Skyscraper, Urban Planning*; **thinking OFF**; **8K & 16K output**; **rule-based CR + STIC** (single/range/periodic constraints + non-duplication across earlier generated sections).
   - **LongProc `pseudo_to_code` / `path_traversal` 2K (arXiv:2501.05414)** — **thinking OFF**, rule-graded, but 2K is too short for 8K–16K caps and 8K fails on 4B–8B.
   - **KOR-Bench `logic`/`operation`/`counterfactual`** (running now) — rule-graded, but `logic` (thinking ON, 6.5K) still hides length inside `<think>`, risking the MATH stopping confound.
   - **Recommend ONE:** **LongGenBench (arXiv:2410.04199, thinking OFF, 8K & 16K, rule-based CR + STIC)**; gate 40 uncompressed 4B items (ends ≥85%, STIC 50–85%, KV2 drop ≥10 pp) right after step 306 stage 2.
2. **Next method experiment & score change:** Run `LRAF` vs. `G` vs. `G-swap` under `fill` (§3); if calibration shift `< 1.3×` or `LRAF - G < +2.0` pp, switch from token-reweighted linear Fisher to finite-step single-unit KL under `fill`.
3. **Nearest published work:** **PM-KVQ (2505.18610v2)** lowers KV only (no state, no joint score); **2611.38968** uses a static uniform KV×state grid + 16-bit error feedback (no dynamic per-head lowering); **BDR+LRB (2610.15709)** merges a state bypass periodically using write-only loss (no attention/read weighting, no KV); **GGA+PW (2610.39931)** and **PN-Mix (2610.19605)** score one memory statically with unweighted gradients/pair-norms. None combines periodic-flush state coding with attention-weighted joint dynamic KV+state scoring.
4. **Question for the user:** Should we adopt LongGenBench (thinking off, 8K–16K rule-graded output) alongside MATH/ZebraLogic as our content-retention evaluation once a 40-item uncompressed 4B gate passes?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): met by keeping dynamic per-head state + KV lowering under fixed `.50`/`.60` caps.
- 2026-12-27 ("같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아 아"): met by targeting the joint state-vs-KV decision score (`LRAF`) as the primary experiment.
- 2026-12-28 ("정답률을 직접 사용하는방법이잖아"): met by computing `LRAF` strictly from label-free attention mass and calibration-text Fisher gradients.
- 2026-12-28 ("그니까 이제 결정한 세팅만 돌리라고 베이스라인들은"): met by deferring PM-KVQ under `fill` and keeping only settled baselines.
- 2026-12-29 ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고 지금 태스크가 출력을 잘끊어야 정확도가 오르는거지 이게 일반적으로 적용되는게 아닌거 같은데?"): met by stopping stopping-dominated MATH/Zebra gating for score changes and moving to content-retention evaluation.
- 2026-12-29 ("토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까"): met by keeping units strictly per state head and per KV head (K/V).
- 2026-12-30 ("그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?"): met by staying on Qwen3.5-4B and fixing the evaluation and score bottlenecks first.
- 2026-12-30 ("여러가지 테스트 해서 뭘로 사용할지 제안해"): met by comparing three published long-output tasks and recommending LongGenBench (arXiv:2410.04199) for user approval.
