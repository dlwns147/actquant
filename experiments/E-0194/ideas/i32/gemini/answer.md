### 1. User Goal, Exclusions, and What the Results Show

The user's goal (2026-12-24, 12-30, 12-31) is a general, theory-grounded method for hybrid models that dynamically shrinks recurrent state and KV cache under a fixed runtime memory cap (`.50`–`.80` of uncompressed-at-target) as output grows, aiming for three contributions: (1) an effective, efficient score and search for dynamic KV+state mixed precision, (2) an effective state quantization method under dynamic mixed precision, and (3) other goal-specific insights. The method must transfer across hybrid architectures (tested on small non-GDN models).

The user ruled out: heuristics, hand-set knobs, added forgetting, forced endings, accuracy-based scores, head/layer grouping, token-position/eviction (deferred), FP16 state starts (state starts at 8-bit + PW, widths `{8,6,4,3,2}`; KV starts at 4-bit, widths `{4,3,2}`), and further runs of static GGA+PW+KV (`2027-01-01`). One user question remains open (`2026-12-31`): whether to standardize state rounding on once-in-9 writes or every write.

**Established:**
- Our stored-path state-head price is retired on Qwen: GGA+PW's published head cost (`Og`) beats or ties it (`Op - Og = -3.75 [-6.6, -0.9]` at 8K/16K `.50`), and fixed-text KL orders them backwards (`1.70x` higher KL yet better answers).
- Our custom state codec (dither, RSR, write correction) is retired on main tasks (`X - Op = +0.44 [-2.31, 3.12]` pooled), and stall-gated stochastic rounding is killed on Qwen (`1.2–44x` worse KL, step 394).
- On main tasks at `.50`, `Og` beats all PM-KVQ baselines (`+9.0` to `+34.0`), mainly by reach (falling state), plus `+3.50 [0.7, 6.4]` over `Ob` (PM-KVQ plain layer KV order, one-by-one). At `.60`, `Og` does not beat PM-KVQ on a 5-bit GGA+PW state (`H`).
- On Qwen counters (`.50`), `Oa` (fixed `@5` state, one-by-one KV) beats `Od` (bulk KV at `H`'s tokens) by `+2.52 [1.19, 3.82]`, while `Og - Ob = -0.28` and `Og - Oa = +0.14`.

**Left out of [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/facts.md) from [results.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/results.jsonl):**
- On counters `.50`, our KV order actually has *worse* second-half recall hazard (`1.18 [1.05, 1.32]`, step 391), and `X` (old state code, every-write) beat `Op` by `+2.53 [0.90, 4.23]` at `.60` (step 372).
- Step 373 (`r4947`) shows every-write vs once-in-9 nearest KL is `2.97x` (8-bit), `3.28x` (6-bit), and `6.45x` (4-bit; `123–318x` on counters).
- In step 393 at 8K `.50`, `Od` (`43.5`) trailed `H` (`48.2`, `-4.75 [-10.8, 1.0]`), so `Oa - Od` (`+6.50`) may include a driver-start penalty.

---

### 2. Competing Causes

**A. Where are the 7–8 lost counter lines (uncompressed `53.9` vs `Og` `45.6` at `.50`, `47.0` at `.60`)?**
1. *Every-write state rounding (starting 8-bit + lowered state)*: Under once-in-9 (`G`), exact-prompt loss is only `6.3` lines at `.50` (`47.6`) and `3.0` at `.60` (`50.9`), and `nothing lowered` reaches `53.1`. Switching to every-write drops `.60` by `3.9` lines (`50.9 -> 47.0`) and spikes 8-bit/4-bit KL `3–318x`. **Predicts:** `53.9 - C8e >= 4` lines (starting 8-bit every-write alone loses most of the gap), while `Ok - Og` and `Ot - Og` are `< 2`.
2. *Lowered state cuts (`8 -> 2` bit)*: **Predicts:** `Ok - Og >= 2` lines, `Ot - Og < 1`.
3. *Lowered KV cuts (`4 -> 2` bit)*: **Predicts:** `Ot - Og >= 2` lines, `Ok - Og < 1`.

**Best supported:** (1) every-write state rounding carries ~4–5 of the 8.3 lines, with ~1–2 lines each from KV cuts and state cuts.

**B. Is step 393's `+2.52` gain WHEN KV falls (lazy one-by-one delay) or WHICH units fall how deep?**
1. *Timing/delay*: **Predicts** `On - Od >= 1.9` and `Oa - On < 1.9`, where `On` uses one-by-one timing in uniform layer order (all 64 units `4->3` before any `3->2`).
2. *Unit/depth heterogeneity* (pushing 12 V-units to 2-bit to spare K-units): **Predicts** `Oa - On >= 1.9` and `On - Od < 1.9`.

**Best supported:** (1) timing, because step 391 already showed `Og - Ob = -0.28` on counters (unit order added zero lines once one-by-one timing was used).

---

### 3. Next Test, Ceiling (`M`, `U`), and Owed Work

Per [gap.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/gap.md), set **`M = 1.9` lines** (smallest gain changing method choice). Total room over `Og` at `.50` is `53.9 - 45.6 = 8.3` lines ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/facts.md)), but per-part ceilings **`U` under every-write are unknown** (no `nothing lowered` or part-split row exists). Measure `U` before building any method.

**ONE test to run first:** Qwen3.5-4B, 100 counter texts (720 lines), `.50` cap, exact prompt, every-write nearest + PW (`2.8` GPU-h for 4 new arms, paired against `Og` `45.6`, `Oa` `45.4`, `Od` `42.9` on file):
1. `C8e`: nothing lowered (state 8-bit every-write, KV 4-bit). Measures starting-code + every-write loss (`53.9 - C8e`) vs total cut loss (`C8e - Og`).
2. `Ok`: `Og`'s exact KV cuts, state fixed at 8-bit every-write. Measures state-cut `U` (`Ok - Og`).
3. `Ot`: `Og`'s exact state cuts, KV fixed at 4-bit. Measures KV-cut `U` (`Ot - Og`).
4. `On`: `@5` state (as `Oa`/`Od`), KV lowered one unit at a time when full in `Od`'s uniform-depth layer order (all 64 `4->3` before any `3->2`). Splits step 393 into timing (`On - Od`) vs units/depth (`Oa - On`).

**Decision rules (`M = 1.9`, 95% paired CI):**
- `53.9 - C8e >= 4.0` (CI > 0) and both `Ok - Og`, `Ot - Og < 1.9`: every-write state drift is the bottleneck; stop allocation tuning on Qwen counters, settle the write rule with the user, and target Contribution 2.
- `Ok - Og >= 1.9` or `Ot - Og >= 1.9` (CI > 0): attack that memory's cuts; if `On - Od >= 1.9` and `Oa - On < 1.9`, lazy one-by-one demotion—not our KV price—is the content mechanism.
- In parallel on **Falcon-H1R-7B** (after step 398's PM-KVQ rows finish): run `G2`, `F5`, and `K5` (`owed.md` #74) on counters `.50`.

**From [owed.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/owed.md):** Must come now: `#74` (with `C8e` added). Keep conditional/later: `#75` (only if H1R room `>= 3`), `#76` (free check on `r996`), `#2/#43/#49/#52/#58` (measured peak and original-code checks before final tables). Lost their reason: `#22/#25/#30` (stored-path head order retired), `#26/#44` (Nemotron failed counters gate), `#34/#35` (H1R 8-bit cause already solved by SR in step 360).

---

### 4. What Not to Do and Earlier Mistakes

- **Do not** build a new state/KV score or rounding rule before `C8e/Ok/Ot/On` measures `U`; do not run more Qwen main-task sweeps beyond running steps 396/397 (`.60` ties `H`, `.50` is ending-dominated); do not run Nemotron on counters or stall-gated SR on H1R.
- **Wrong earlier decisions:** (1) Switching `Og` to every-write without measuring `C8e/Ok/Ot` left an unattributed 7–8 line deficit. (2) Crediting `Og - Ob = +3.50` (step 391) to our KV price when all `+34` right came from `+39` ended (`both ended: -2/425`) and counters gave `-0.28` with worse recall hazard—violating the user's warning against equating finishing with allocation quality.

---

### 5. Prior Work and Question for the User

- **Nearest published work** ([near.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i32/gemini/near.md) + live web): **PM-KVQ** (`2505.18610`) progressively lowers KV under a cap via gradient-L1 sensitivity + IP, but lacks recurrent-state co-allocation and per-unit lazy demotion. **Downshift** (`2612.18060`) demotes KV at runtime by an offline layer order, with no recurrent state. **Joint KV+State** (`2611.38968`) is static uniform grid search and collapses without 16-bit error feedback. **GGA+PW** (`2610.39931`) is static state-only.
- **Strongest existing method on file:** PM-KVQ (with IP) on a fixed 5-bit GGA+PW state (`H`). It is already in our comparison (original-code IP parity tracked in `owed.md` `#43/#49/#52`).

**Question for the user:** Should our method and all baselines standardize on rounding the recurrent state once every 9 writes or at every write?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): kept dynamic joint KV+state lowering under fixed `.50/.60` caps as the sole target.
- 2026-12-28 ("우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): required measuring per-part `U` and splitting timing vs unit choice rather than claiming reach/utilization leads.
- 2026-12-29 ("지금 태스크가 출력을 잘끊어야 정확도가 오르는거지 이게 일반적으로 적용되는게 아닌거 같은데?"): rejected crediting step 391's ending-only `+3.50` gain to our KV price and prioritized content-based counter attribution.
- 2026-12-30 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점"): routed next steps directly to whether Contribution 1 (KV/state cuts, timing) or Contribution 2 (every-write state rounding) holds the room.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): scheduled `G2/F5/K5` on Falcon-H1R-7B counters in parallel while dropping failed Nemotron counters.
- 2026-12-31 ("상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?"): added `C8e` to quantify every-write cost and surfaced the write-rule choice as a one-sentence question for the user.
- 2027-01-01 ("GGA+PW + KV 고정 배분 는 재지 마셈"): excluded static GGA+PW+KV from all recommended runs.
