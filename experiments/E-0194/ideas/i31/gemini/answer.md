### 1. User Goal, Exclusions, and What the Results Show

The user wants a principled, general method for hybrid models (not Qwen3.5 alone) that dynamically shrinks recurrent state and KV cache together under a fixed memory cap as output grows, with a clear contribution of our own that removes a loss our current method (`Og`) still suffers—not merely beating rivals that waste memory. Excluded: accuracy or non-termination in the score, forced endings, token-level KV cuts or eviction, unit grouping, multi-request pools, FP16 state starts, ungrounded added forgetting, non-hardware-friendly codecs, and further GGA+PW fixed-split runs.

**Established:** At `.50`, `Og` beats PM-KVQ on every fixed state (`+9.0` at 4K, `+12.3` at 8K, `+9.0` at 16K; `+3.5` to `+7.9` lines on counters), but nothing finer inside the cut rule earns answers: neither our head price (`Op - Og` = `-1.1 [-3.8, 1.6]` pooled; counters `+0.15`) nor the exact exchange rate (`Og - Oq` = `+2.4 [-0.9, 5.5]`; counters `+0.36`). Only pushing state *lower* (`Oh`, KV×4) hurts (`-4.5 [1.4, 7.6]` pp; counters second-half slip hazard `0.88 [.80, .98]`). At `.60`/`.70`, `Og` has no lead over the best fixed-state PM-KVQ.

**Left out of `facts.md` (in `results.jsonl`):**
1. **The true Qwen counter gap is 6.9–8.3 lines, not 1.5–2:** Uncompressed is `53.9` vs `Og` `45.6` (`.50`) and `47.0` (`.60`) (`r4466`, `r4467`, `r5112`, `r5113`). The ~2–3 line gap (`EE - G = +3.18 [1.88, 4.43]`, `r4432`) was under once-in-9 folding (`G`: `47.6`/`50.9`); reverting to every-write `Og` lost another `2.0–3.9` lines.
2. **At `.60`, `Og` ties a *different* fixed-state oracle at each length:** PM-KVQ@5 ties at 4K/8K (`74.5`/`65.8`) but trails at 16K (`62.0` vs `67.2`), while `@6` ties at 16K (`65.2`) but drops `-10.4` pp at 4K (`r4536`, `r5033`, `r5126`). Still, `Og`'s `25–32%` `.60` misses have **unknown ceiling `U`** because uncompressed W4 is unmeasured.
3. **State-matrix re-quantization error dominates across hybrids:** On Falcon-H1R-7B, the 8-bit state matrix alone is `67.1%` of total joint-queue KL (`r4398`, `r4419`), of which `96.9%` is coherent RTN bias (`SR/nearest = 0.031`, `r4495`; real queue `0.534`, `r4721`). Yet uniform SR ruins Qwen (`1.58–25.9×` worse, `r4947`) and hurts Nemotron at 4–3 bit (`2.24×`, `1.23×`, `r4629`).

---

### 2. Cause of the Lead, Its Absence, and What Stands in the Way

- **Why `Og` leads at `.50` and not `.60`:** At `.50`, letting state drop buys **reach** (4K: `+13.5` pp beyond PM-KVQ@5's wall, `-0.2` inside, `r4972`) and starting at 8-bit instead of static 5-bit **delays state error** (8K/16K: `+7.2`/`+7.0` pp inside reach; counters first-half slip hazard `0.79–0.89`, second-half `0.95`). At `.60`, zero texts hit full memory, so reach vanishes, and a length-matched 5- or 6-bit GGA+PW state already sits on Qwen's flat plateau.
- **Why nothing finer in the cut rule earns answers — competing causes:**
  - *(H1) Short-exposure cut ceiling:* Gradual cuts occur mainly in the last `128–1,000` tokens (`r4042`). All cuts together cost only `+1.72 [0.93, 2.49]` lines on Qwen counters (`r4432`) and `0–2` pp inside the `.50` wall (`r4976`). *Predicts:* any cut-order fix yields `< 2` lines / `< 2` pp.
  - *(H2) KL-to-answer mismatch:* Fixed-text KL misorders plans (`Og/Op` KL `1.70–2.20×`, `r5109`), so a better cut metric would unlock `> 3` pp. *Refuted* by H1's ideal-cut ceiling (`r4432`, `r4976`).
  - *(H3) Unresolved bias–variance conflict in state-matrix rounding under falling widths:* Re-quantizing a recurrent state $S_t = a S_{t-1} + U_t$ on step $\Delta(b)$ traps entries with update $|\delta| < \Delta/2$ in a dead-zone. RTN freezes them, accumulating coherent bias $\text{Bias}_{\text{RTN}}^2 \approx \Delta^2 p^2/(1-a)^2$ (where $p = |\delta|/\Delta < 1/2$); uniform SR removes bias but injects variance $\Delta^2/6$ on active/fast entries. As $b$ falls during dynamic allocation, $\Delta(b)$ jumps $2–4\times$, shifting entries across the crossover.
- **Best supported:** **H1 + H3.** H1 closes finer cut-ordering on Qwen (`U < M`); H3 explains the large cross-hybrid state loss (`67%` of H1R KL; `5–8` lines on Qwen counters).

---

### 3. Method, Ceiling (M, U), and First Test

**Method — Decay-Gated Dead-Zone Stochastic Rounding (DG-DZSR):**
At each state-matrix quantization of head $h$ at current width $b$ (step $\Delta_{h,b}$, prior quantized code $q_{\text{old}}$, pre-quantization normalized value $u = S_{\text{new}} / \Delta_{h,b}$, effective per-step retention $a_h \in (0,1)$ from the model's own decay gate):
1. Compute $q_{\text{rtn}} = \text{round}(u)$ and fractional residual $p = |u - q_{\text{old}}|$.
2. Equating steady-state RTN bias squared $\Delta^2 p^2 / (1-a_h)^2$ to SR variance $\Delta^2 p(1-p) / (1-a_h^2)$ gives the exact parameter-free crossover $p > (1-a_h)/2$.
3. Apply stochastic rounding **if and only if** $q_{\text{rtn}} = q_{\text{old}}$ (dead-zone) **and** $p > (1-a_h)/2$:
   $$q_{\text{new}} = \begin{cases} \lfloor u \rfloor + \mathbf{1}[r < u - \lfloor u \rfloor], & \text{if } q_{\text{rtn}} = q_{\text{old}} \text{ and } |u - q_{\text{old}}| > \frac{1-a_h}{2}, \\ q_{\text{rtn}}, & \text{otherwise,} \end{cases}$$
   with $r \sim \text{Uniform}(0,1)$. Zero extra bytes, zero hand-set constants, zero calibration; one compare + masked PRNG inside the existing write kernel. As $b$ drops dynamically, $\Delta_{h,b}$ rises and $p$ shrinks, automatically reverting low-bit/fast entries to RTN while unblocking slow-decay stalled entries.

**M and U:**
- *Cut-order refinement:* `M = 3.0 pp` / `2.0 lines`; `U = 1.72` lines (`r4432`, `C8 - G`) and `≤ 2.0 pp` (`r4976`) → **`U < M` (closed)**.
- *DG-DZSR on Falcon-H1R-7B (joint queue KL):* `M = 10%` KL reduction; `U = 46.6%` (`r4721`, `1 - 0.534` from removing coherent RTN bias) → **`M ≤ L`**.
- *DG-DZSR on Qwen3.5-4B / Nemotron:* `U` over nearest is **unknown** (uniform SR failed due to fast/active-entry variance); the first test measures it directly alongside H1R.

**ONE test to run first (~2 GPU-h, KL gate before answers):**
Real gradual joint queues at `.50` (8 unseen texts each, same `Og` schedule, plain PW, every-write and once-in-9) on **Falcon-H1R-7B (8K)**, **Qwen3.5-4B (4K)**, and **Nemotron-3-Nano-4B (4K)**.
- **Arms:** (1) `nearest`, (2) uniform `SR`, (3) `DG-DZSR`, (4) control `DZ-SR` (dead-zone only without the $(1-a_h)/2$ gate).
- **Kill rule:** Kill DG-DZSR if on H1R `DG-DZSR / nearest > 0.65` (fails to capture coherent-bias removal) OR on Qwen/Nemotron `DG-DZSR / nearest > 1.03` (still leaks SR variance).
- **Next:** If PASS on all 3 models → run DG-DZSR in `Og` on Qwen counters (`.50`/`.60`, bar `≥ +2.0` lines over `Og`) and Qwen 8K `.50` answers, plus physical peak check (`owed 2`). If killed because Qwen/Nemotron still > `1.03` → inspect $a_{\text{eff}}$ (GDN key-erase term $1-\beta\|k\|^2/d$); if still killed → close rounding permanently and escalate `.60` uncompressed ceiling + floor-byte levers to the user.

---

### 4. What Not to Do Now, Wrong Decisions, and `owed.md`

- **Do NOT run now:** New state-head prices, exchange-rate sweeps, or Qwen `.60`/`.70` comparisons before uncompressed W4 is run; H1R multi-seed puzzle answers (~22 seeds needed, `r4377`); Nemotron puzzles (`U = 3.9%`, `r4262`); any user-held arm.
- **Wrong earlier decisions:** (1) Closing Contribution 2 on 2027-01-01 03:04 based on whole-model nearest vs SR ignored H1R (`32×` RTN loss) and entry-level dead-zone gating. (2) Chasing head-price/exchange-rate tweaks (`steps 383–390`) after `r4432`/`r4976` already showed `U < M`.
- **`owed.md`:** `owed 2`, `43`, `49/52` remain required before final equal-memory/`.60` claims (not blocking the 2-GPU-h KL gate). `owed 22`, `25`, `26`, `30`, `35`, `61` have lost their reason or are done.

---

### 5. Prior Work and Question for the User

- **Nearest published work:** **Low-Discrepancy Dither (`2609.39185`, App. D)** gated RTN vs Weyl by a hand-set decay threshold $\tau^*$ alone—ignoring both the dead-zone condition and update size $p$ vs $(1-a)/2$—and failed (`0/15`). **BDR (`2610.15709`)** forces deterministic full-step pushes on lost updates (which inflated length `+1,827` tokens, `E-0190 r14`). **Uniform SR (`2611.01864`, `2612.29580`)** hurts Qwen (`1.6–25.9×`) and Nemotron (`2.24×`). **Joint KV+State (`2611.38968`)** uses static uniform widths + 16-bit error feedback (18–24 bits/value). **PM-KVQ (`2505.18610`)** and **Downshift (`2612.18060`)** are KV-only.
- **Strongest existing method on file:** PM-KVQ (`2505.18610`) on GGA+PW (`2610.39931`) fixed state is already in our comparison (and beats `2611.38968` on our menu); its public-code pairing at `.60`/`.70` (`owed 49/52`) is pending.
- **Question for the user:** May we run the uncompressed W4 row on the 200 main items to establish whether any recoverable loss exists at `.60`, and may we test PM-KVQ under once-in-9 folding so periodic folding can stay in our method?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): met by keeping dynamic joint KV+state lowering under fixed `.50` cap as the setting.
- 2026-12-28 ("the METHOD must hold a contribution of its own... No hand-set values, no heuristics" / "the size of our gain comes from existing methods using the memory badly"): met by proposing parameter-free DG-DZSR derived from the bias-variance crossover and retiring cut-order tweaks where `U < M`.
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"): met by targeting Contribution 2 where `U ≥ M` while honestly closing fine cut-ordering on Qwen.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): met by testing DG-DZSR simultaneously on Falcon-H1R-7B, Qwen3.5-4B, and Nemotron-3-Nano-4B.
- 2026-12-19 ("같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"): met by zero-extra-byte, single-compare DG-DZSR inside the existing state write kernel.
- 2026-12-26 / 12-28 / 12-29 (no accuracy or non-termination in the score; no forced endings; no token-level KV cuts; no added forgetting): met—DG-DZSR uses only local recurrence decay $a_h$ and quantization step $\Delta_{h,b}$.
- 2027-01-01 ("GGA+PW + KV 고정 배분 는 재지 마셈"): met—excluded from all proposed runs.
