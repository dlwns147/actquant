### 1. User Goals, Established Facts, and Omissions
From [user_words.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/user_words.md) and [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/CHARTER.md), the user wants a general, hardware-friendly method for hybrid models that dynamically shrinks recurrent state (`8→6→4→3→2` bit with PW) and KV (`4→3→2` bit) at head granularity under a fixed peak memory cap, delivering: (1) an effective score and search, (2) a state quantization method for falling widths, and (3) other goal-specific insights (12-30). The user ruled out heuristics, accuracy- or termination-trained scores, added forgetting unless generally useful across long outputs, head grouping, token-level/eviction methods now, forced cutoffs, and further GGA+PW fixed-split runs (01-01).

[results.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/results.jsonl) establishes that our joint allocation alone (`Op`, rivals' nearest+PW state code) beats all four PM-KVQ rivals at `.50` (4K `+13.2` to `+38.2` pp, r4970; 8K `+7.5` to `+20.5` pp, r4972; counters `+3.32` to `+7.77` lines, r4928), and beats PM-KVQ by 50–80% in real-queue KL across Qwen, Nemotron, Tiny-R, and Falcon-H1R. However, at `.60` neither `X` nor `Op` beats 5-bit PM-KVQ (4K `-2.0`, r4974; 8K `+0.2`, where `X` wins puzzles `+9.6` but loses maths `-11.0`, r4939).

Four critical facts in [results.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/results.jsonl) and [tried.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/tried.md) are omitted from [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/facts.md):
1. **Once-in-9 (`G`) already lost to `X` on Qwen main tasks** (`-6.2` at 4K .50, r4075; `-3.5` at 8K .50, r3913; `-4.5` at 8K .60, puzzles `-10.1`, r3918), repeating E-0187's `Q9` lengthening penalty (`tried.md` r32/r44).
2. **`X`'s state code did show answer gains**, not KL only: `+2.53 [0.90, 4.23]` on counters `.60` (r4928) and `+9.2 [1.4, 17.1]` on 8K `.50` puzzles (r4972).
3. **Inside `X`'s state code**, write correction does nothing to KL (`.98/.99`, r4988/r4999), 2-bit dither hurts KL (`1.50×`, r4947; RSR without/with dither `.880`, r4999), and RSR at *every* write blows up 4-bit KL (`2.22×`), whereas RSR *once in 9 writes* cuts KL in half at 6/4/3 bit (`.58/.51/.52×`, r4978) and reaches `0.84` vs `X`'s `2.26` m nats at 7.5K.
4. **Static low-bit states induce early closing on MATH**: in 8K `.60` maths, 5-bit finishes `95/182` while 8-bit `N` (`74`), 6-bit `I` (`76`), and `X` (`75`) all finish ~20 fewer—mirroring `exact − HX = −15.9` at 4K, `+1.1` at 8K, `+12.5` at 16K (`user_words.md` 12-23).

### 2. Root Cause (Competing Explanations)
**A. Coherent-bias vs. incoherent-variance regime flip (Contribution 2, best supported for the state codec).** Re-quantizing a recurrent state every $P$ steps with step $\Delta_b$ creates coherent cross-fold bias (energy $\propto (1-a_h^P)^{-2}$) and per-fold variance ($\propto \Delta_b^2$). On non-erasing Mamba-2 (H1R), coherent bias dominates (random sign removes 97.5% of 8-bit KL, r4495), so stochastic rounding (SR) wins at all widths (`.067–.846×`, r4622). On key-erasing GatedDeltaNet (Qwen), negative feedback self-corrects slow bias, so SR (`1.6–26×`) and dither (`1.5×`) hurt while nearest/RSR wins (r4947). On Nemotron (Mamba-2), SR wins at 8 bit (`.88×`) but flips to nearest at 4/3 bit (`2.24/1.23×`, r4629) as $\Delta_b$ grows. *Rival account (fixed codec + write correction)* predicts one rounding rule works across widths and hybrids; refuted by r4622/r4629/r4947.

**B. Early-close truncation artifact at `.60` 4K/8K (best supported for the 5-bit tie).** At `.60` 4K/8K, `X` hits the target length cap, not full memory. Static 5-bit quantization shortens MATH CoT (finishing `95/182` vs `74–76` for 8-bit/6-bit/`X`). *Prediction vs. rival (X's cuts hurt MATH reasoning)*: an uncompressed FP32-state/BF16-KV run on the same 8K items will finish ~75/182 (losing to 5-bit on 8K MATH), whereas the rival predicts uncompressed finishes $>95/182$.

### 3. Solution (Contribution 2) and First Test
**Method — Deferred-Fold Stored-Path-Selected Rounding (DF-SPR):**
1. **Deferred fold ($P=9$):** Accumulate 8 writes in the existing FP8 PW queue (0 added bytes; `2.8×` faster writes, r3885) and fold into quantized $M$ once per 9 steps.
2. **Width-adaptive rounding from $\mathcal{R}=\{\text{nearest}, \text{SR}, \text{RSR}\}$** (drop 2-bit dither and `b, c` write correction):
   - `nearest`: symmetric RTN on GGA row×column scales;
   - `SR`: unbiased stochastic rounding on the same grid;
   - `RSR`: read-shaped rounding using calibration read Gram matrix ($\mathbb{E}[q_tq_t^\top]$ for GDN, $\mathbb{E}[C_tC_t^\top]$ for Mamba-2; 1 shared FP32 table, 0 per-request bytes; $\lambda$ from calibration).
3. **Zero-hyperparameter selection:** In the same offline calibration pass that computes stored-path prices $c_h(b,r)$ for each head $h$, width $b\in\{8,6,4,3,2\}$, and $r\in\mathcal{R}$, pick one rounding mode per width $r^*(b)=\arg\min_{r\in\mathcal{R}}\sum_h c_h(b,r)$ (per-width avoids H1R's per-head overfitting, r4721 `SB/SS=1.054`). Feed $c_h(b, r^*(b))$ and KV prices into the existing single greedy queue.

**M and U** ([gap.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/gap.md)): $M=+3.0$ pp on main tasks (`+2.5` lines on counters). On counters, $U = \text{uncompressed}-\text{Op} = 53.9-45.4=+8.5$ lines at `.50` and $53.9-46.9=+7.0$ at `.60` (r4928; $U>M$). On 4K/8K `.60` main tasks, **$U$ is unknown** (no uncompressed row on file); per `gap.md`, measuring $U$ comes first.

**ONE test to run first (Qwen3.5-4B, ~5 GPU-h):**
- **Arms:** (1) `U_exact` (FP32 state + BF16 KV) on the 200×2 main items at 8K cap (measures $U$ and tests Cause B); (2) `DF-SPR` (prices retaken under $P=9$ + RSR, no dither/correction) on 8K `.50`/`.60` main items and `.50`/`.60` counters (100 texts) against on-file `X`, `Op`, `H/E`; (3) `Op-P9` (our cuts + nearest at $P=9$) on counters to isolate RSR from $P=9$.
- **Kill / next:**
  - If `U_exact` finishes $\le 80/182$ on 8K `.60` maths: Cause B confirmed; move `.60` verdicts to 16K and stop optimizing 8K `.60` MATH against 5-bit.
  - If `DF-SPR - X <= -2.0` pp at 8K `.50` (repeating `G`'s lengthening) OR `DF-SPR - Op < +2.5` lines (95% CI includes 0) on counters: **kill `P=9` for Qwen answers**; test `P=1` + RSR (no dither) on Qwen and rely on cross-architecture SR/nearest selection for Contribution 2.
  - If `DF-SPR` beats `Op` by $\ge +3.0$ pp at 8K `.50` (or $\ge +2.5$ lines on counters) without lengthening vs `X`: run `DF-SPR` at 16K `.50`/`.60` and in the coupled-draws H1R pilot.

### 4. What Not to Do Now & Owed Audit
- **Do not** tune `b, c` write correction, 2-bit dither, per-head `(bits, slots)`, or KV-price weights (all closed by r4988, r4999, r4072, r3973, r4383).
- **Do not** run uncoupled H1R answers (needs ~22 seeds/side, r4377).
- **Wrong earlier decision** ([decided.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/decided.md)): keeping 2-bit dither inside `X` after r4947/r4999 showed it hurts KL (`1.50×` held, `.880` without it at 7.5K), and evaluating `.60` 4K/8K without `U_exact`.
- **[owed.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/owed.md):** Must complete before final claims (not blocking the first test): `2`, `33`, `43`, `57`, `59/62`. Lost reason (drop): `8, 12, 13` (slots retired), `19` (KV price flat), `25` (SP at ceiling, r4386), `44` (Nemotron has no answer room). `1` awaits the user's question below.

### 5. Specific Question, Prior Work, and User Question
The asked question is right, except `.60` 4K/8K is likely confounded by early closing (Cause B), so testing `U_exact` beside `DF-SPR` is required.

Against [near.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i28/gemini/near.md) and live search: **ReplaySSM** (`2610.13778`) and **PACE** (`2610.29545`) publish periodic deferred folding; **2611.01864 / 2611.12127 / 2612.29580** publish SR for static recurrent states. None handles dynamically falling widths across hybrid families where the optimal rounding flips by architecture and width, nor selects `(width, rounding)` via one stored-path price alongside KV. The strongest existing method on file—**PM-KVQ on 5-bit GGA+PW** (`H/E`)—is already in our comparison (and `2611.38968` with PW is too); **PM-KVQ + ReplaySSM/PACE (`P=9`)** is not yet in the rivals pending alignment.

**Question for the user:** Should all baselines also use once-in-9 deferred folding (`P=9`) when evaluating our state codec, or should baselines stay at their published per-write (`P=1`) rule?

Requirements:
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"): DF-SPR unifies Contributions 1 and 2 via stored-path selection of width-adaptive rounding under deferred fold.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): DF-SPR handles the opposite rounding regimes of GDN (Qwen) and Mamba-2 (H1R, Nemotron) without model-specific heuristics.
- 2026-12-19 G-97 ("하드웨어 친화적이어야 됨") & 2026-12-28 ("PW는 모든 state quant 에 넣는게 아니냐고"): reuses the existing PW queue at zero added bytes and 2.8× faster writes, with one rounding mode per width.
- 2026-12-31 ("상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?"): included `Op-P9` control and escalated the baseline alignment choice to the user.
- 2027-01-01 ("GGA+PW + KV 고정 배분 는 재지 마셈"): omitted fixed-split GGA+PW from all proposed runs.
