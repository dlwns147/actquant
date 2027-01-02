### 1. What the user wants, and what they ruled out or doubted
Later words govern. Under fixed W4 weights and a fixed runtime memory cap (`.50` and `.60` of uncompressed KV4 + 8-bit state + 128-token exact window), the goal is to dynamically shrink recurrent state (`{8,6,4,3,2}` bits, head-level, PW queue) and attention KV (`{4,3,2}` bits, head-level, starting at 4) as output grows, generalizing across hybrid architectures and long-output tasks (MATH, ZebraLogic, KOR-Bench logic main; counters beside). Only two contributions count as progress (2026-12-30, 2027-01-02): **(C1)** an effective, efficient score and search—explicitly asking whether a score *outside* the KL/JSD/gradient closeness family works (2027-01-02)—and **(C2)** a hardware-friendly state quantization method under dynamic mixed precision.

Ruled out or set aside: W/KV joint optimization; long-input tasks; token-level eviction/blocks (BreadthKV) and cross-request memory pools for now; head grouping; V < 2 bits or state > 8 bits; accuracy/labels in the score; forced-cutoff grading; hand-tuned added forgetting or closing-only heuristics unless general and trade-off-aware; `.70/.80` caps and static GGA+PW reruns; and reporting reach/peak/ceiling checks without a new method.

---

### 2. Approaches, scope, unrun kinds, and over-interpreted scopes
- **Closeness-family per-unit scores (KL / JSD / gradient / stored-path Fisher; GGA+PW, STEPQuant, PM-KVQ, RateQuant, LoopKV, web KL-lens/Fisher-ILP):** Run on Qwen3.5-4B (4K/8K/16K, `.50/.60`, 4 tasks) and Mamba-2 hybrids (Falcon-H1R-7B, Nemotron-4B, Tiny-R-0.6B; 4K/8K KL, H1R counters). *Shows:* one joint queue (`Og`) beats PM-KVQ@5 by `+5.53 pp [2.52, 8.62]` at equal measured peak (`.50`, 3 tasks, [results.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i58/gemini/results.jsonl) step 420), mainly via longer reach and one-by-one KV cuts. Stored-path Fisher beats GGA in KL (`.709` on H1R, `.779` on Nemotron) but *loses* in answers (`-3.75 pp` Qwen step 383; `-0.92` H1R step 398c). Both fixed-text KL (step 387) and own-text divergence `D` (step 423) invert answer order (`W9` beats `W1` by `-2.05` m-nats while losing `-7.25 pp`). *Cannot show* how to rank answers.
- **Whole-plan / surrogate search (AMQ, EvoPress, CASA, CLADO, MOSAIC, SaturQ):** Run only on fixed-text KL at Qwen 4K `.50` (steps 236, 243, 294: best `.972` of X, failed 3% bar). *Cannot say* what surrogate search does on a non-KL objective.
- **State codecs (GGA+PW, PACE, LeapQuant, ReplaySSM, BDR, Weyl, SR, LinQuant, SPARE):** Write compensation, quad dither, RSR, error-carry into waiting writes, kept grids, and rotation all failed or hurt on Qwen (steps 322d, 376, 410, 418b). SR helps H1R (Mamba-2) but harms Qwen (GDN, 2–26x KL, step 373). Once-in-9 folding gains `+3.50 pp` on Qwen counters (step 399b) but loses `-7.0 pp` on 8K reasoning (step 429).
- **Never run here:** (1) **Non-KL net-byte / length-elasticity + top-1 margin-flip scores** (ThinKV/ReCo length cost + EAR/margin stability); (2) **Loud-channel-split state quantization** (step 410f found 1 value channel/head carries 51–55% of state rounding error); (3) **Online subspace recycling** (FastRebase); (4) **Online per-request adaptive cuts** (RoCoKV/MetaKV).
- **Results whose scope is too small for their conclusions:**
  - *Step 407 (`.60`) & Step 432 (`.50` state@8):* Compare `Og` against `nothing lowered` (still 8-bit every-write state + 4-bit KV) *inside Og's wall*. Largest effect visible inside Og's wall is `W4_alone - Og = +1.78 [-1.17, 4.72] pp` (step 422), hiding the `+6.0 [2.8, 9.1] pp` wall gap (`pool409.txt`) and the `17.4 pp` swing across 8-bit write rules (`W1` vs `R1`, step 429).
  - *Step 427 (4-order oracle `+0.75 pp`):* Bounded to both-ended content (already 97.5%, ceiling `2.5 pp`) across 4 KL-derived orders.
  - *Step 435 (H1R counters `exact - SR = -0.32 pp`):* Closes only H1R counters over SR; Qwen counters still have `+4.21 [1.77, 6.58] pp` room (step 399b) and H1R puzzles (`n=109`, 1 seed, step 335) can only resolve `>=10 pp`.

---

### 3. Problem most worth solving now, cause, and rival
**Problem:** The **KL-to-accuracy inversion** in dynamic hybrid compression—closeness metrics prefer lower-KL state schedules and buffered write rules (`W9`, `Op`, `SP`) that lengthen reasoning traces and hit the `.50` memory wall (`-3.75` to `-7.0 pp`), while the remaining `+6.0` to `+7.9 pp` gap to W4-uncompressed sits at that wall and `+3.5` to `+4.2 pp` of content loss sits in Qwen's every-write state codec.

**Supported cause:** In slow recurrent heads, removal and write nearly cancel ($\cos = 0.93$), so rounding suppresses net state updates by 15–66% at 6–2 bits (steps 430–431), while 1 loud value channel per head takes 51–55% of the column-scaled rounding error (step 410f). This shifts reasoning progression and stopping time without appearing proportionally in token-averaged KL.

**Rival account:** Inside `.50`, `Og` is already at the fidelity ceiling (`W4_alone - Og = +1.78 pp` inside its wall, step 422); any score or codec beating `Og` on reasoning is only exploiting accidental early-closing/forgetting (which breaks counters by `-21.2 pp`, step 268), not better allocation.

---

### 4. The one observation separating the approaches
**Build:** One 2-part test on **Qwen3.5-4B** (GDN) and **Falcon-H1R-7B** (Mamba-2) at `.50` equal measured peak (page pool, `step 413`).
- **Non-KL Score (`NonKL-Q`, C1):** On 32 non-verdict calibration prompts (16 reasoning, 16 counter; 2 seeds), take W4-uncompressed rollouts to 4K tokens. For each unit cut $u$ (or write rule), measure on 512-token free-continuation forks from token 1,024: (a) **confident top-1 flip rate** $F(u) = \Pr[\arg\max p_u \neq \arg\max p_{\text{W4}} \mid p_{\text{W4}}^{(1)} - p_{\text{W4}}^{(2)} > 0.5]$, and (b) **non-negative length inflation** $\Delta L_+(u) = \max(\mathbb{E}[L_u - L_{\text{W4}}], 0)$ (clamped at 0 so artificial shortening is never rewarded). Rank cuts by $F(u) / \max(\Delta B_{\text{imm}}(u) - b_{\text{KV,end}}\Delta L_+(u), \epsilon)$.
- **Loud-Channel Codec (`Og+LoudSplit`, C2):** At each state encode of head matrix $S \in \mathbb{R}^{d_k \times d_v}$, store $j^* = \arg\max_j \|S_{:,j}\|_\infty$ (1 B) and its FP16 scale (2 B) separately; quantize the other $d_v - 1$ columns with one shared scale. Offset the 2.3 KB total by dropping 1 lowest-priority head 8→6 bit.
- **Run:** *Part 1 (~2 GPU-h, 1 L40S):* Score $(F, \Delta L_+)$ on the 5 KL-inverted pairs (`W1/W9`, `W1/R1`, `Og/Op`, `Og/PM-KVQ@5` on Qwen; `G2/SP` on H1R). *Part 2 (~18 GPU-h, 8×L40S):* Compare `Og`, `NonKL-Q`, and `Og+LoudSplit` at equal measured peak on Qwen 8K MATH+Zebra (200×2), KOR-logic (208×2), counters (100×1), and H1R counters (100×1).
- **Kill numbers:** C1 ends if Part 1 orders `< 4/5` pairs right OR `NonKL-Q - Og` upper 95% CI `< +3.0 pp` on Qwen 3-task `.50`, OR loses `>= 1.9 pp` on counters / `>= 1.0 pp` on both-ended accuracy. C2 ends if `Og+LoudSplit - Og` upper 95% CI `< +1.9 pp` on Qwen counters AND `< +3.0 pp` on Qwen 3-task `.50` (or loses `> 1.0 pp` on H1R counters). Both failing supports the Rival.
- **M and U:** $M = +3.0\text{ pp}$ (3-task `.50`, ended loss $\le 1.0\text{ pp}$) and $+1.9\text{ pp}$ (counters). For C1: $U = +4.72\text{ pp}$ inside Og's wall (`step 422`), $+9.1\text{ pp}$ across full `.50` cap (`pool409.txt`). For C2: $U = +6.58\text{ pp}$ on Qwen counters (`step 399b`), $+5.1\text{ pp}$ on Qwen 8K (`step 429`), $+0.56\text{ pp} < M$ on H1R counters over SR (`step 435`).
- **Unrun approaches set aside:** *Online subspace recycling (FastRebase)* is set aside because fixed-basis/rank cuts failed in real queues (1.40–2.34x KL, steps 280–285) and periodic QR rebasing conflicts with hardware-friendly throughput; *online per-request scoring (RoCoKV/MetaKV)* is set aside because steps 415–416 and 428 found zero repeatable item-level schedule preference ($q \le 0.42$, own-early prices 1.17–1.20x worse); *whole-plan surrogate search (AMQ/MOSAIC)* waits until a non-KL score passes Part 1 (step 294 failed on KL).

---

### 5. Parallel prep and one user question
**Beside this run:** (1) Port `cut381.py` single-pass state cuts and the `step 413` page pool into the main driver to fix the 41–81% GPU utilization bottleneck; (2) Gate one additional Mamba-2/hybrid model that achieves `>=40%` accuracy and `>=3K` median length on KOR/Zebra so multi-architecture reasoning verdicts are not bottlenecked by H1R's 109-puzzle variance.

**Question for the user:** If neither the non-KL score nor the loud-channel codec gains `>=3 pp` over `Og` inside the current `{2,3,4}` KV / `{2..8}` state menu, should we lift the hold on token-level eviction or cross-request memory pooling (`pool413b.txt` cuts `.50` wall hits from 28–43% to 0%) to target the remaining 6–8 pp wall loss?

Requirements:
- 2026-12-24 `"정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"`: kept as the core fixed-cap dynamic joint allocation problem tested at equal measured peak.
- 2026-12-27 `"state 는 8+pw부터 시작하는게 낫지 않나?"` & `"4에서 하면 되지 않나? 애초에 우리 kv 탐색공간은 2 3 4 이지 않나"` & `"글고 state 는 head 단위면서 kv 는 헤드단위로 안하나?"`: fixed the menu to head-level KV `{4,3,2}` and state `{8,6,4,3,2}` with PW.
- 2026-12-29 `"망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨"` & `"당연히 그에대한 trade off도 고려해야하고"`: enforced $\Delta L_+ = \max(\Delta L, 0)$ and counter/ended-accuracy guards so the score cannot exploit destructive forgetting.
- 2026-12-29 `"토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까"`: kept token-level eviction/blocks out of the observation and raised only as a conditional user question.
- 2026-12-30 `"일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"`: focused the single observation directly on C1 (`NonKL-Q`) and C2 (`Og+LoudSplit`).
- 2026-12-31 `"다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"`: included both Qwen3.5-4B (GDN) and Falcon-H1R-7B (Mamba-2) in the observation and parallel model gating.
- 2027-01-01 `"80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?"` & `"아직도 태스크는 수학 퍼즐이 다인가?"`: tested at `.50` across MATH, ZebraLogic, KOR-Bench logic, and counters.
- 2027-01-02 `"ㄴㄴ v 내리는 거 하지마셈... 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지."`: kept all improvements strictly methodological inside the existing bit-width menu.
- 2027-01-02 `"KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐"` & `"우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임"`: built C1 explicitly outside the KL/JSD/gradient family via top-1 flip rate and length elasticity, tied directly to the measured KL-inversion gap.
