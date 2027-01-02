### 1. User Intent, Exclusions, and Doubts
**Wants:** Fixed W4 weights; under a fixed runtime memory cap (ratio of nothing-lowered memory, `.50`/`.60` first, 128-token exact KV window), dynamically shrink KV and recurrent state together as output grows. Three contributions: (1) a principled, non-heuristic score and search (units: per-head state, per-head K/V; no grouping), (2) a hardware-friendly dynamic state quantization method (PW in every arm), (3) goal-specific findings. Must generalize across hybrid architectures (beyond Qwen3.5) and long-output tasks (MATH, ZebraLogic, KOR-Bench logic; counters diagnostic). Progress means related work → gap → hypothesis → solution → method, explicitly checking non-KL scores and long-output papers such as OnQ (`2610.29378`).

**Ruled out / doubted:** Ruled out W/KV joint tuning, accuracy inside the score, arbitrary forced cutoffs, long-input tasks (deferred), token-level/eviction units (for now), head grouping, state >8-bit or KV >4-bit, widening the menu/setting (V <2-bit, key-row pruning, multi-request pooling), hand-set heuristics (77 slowest / 98 heads, added forgetting on `</think>`), `.70`/`.80` caps, and claiming mixed existing parts as our contribution. Doubted that stopping/forgetting is general, that KL/gradient is the last word, and that the per-head W1/W9 split (steps 443–446) is meaningful or new.

### 2. What the Work Rests On Now
- **Method (`Og`):** One greedy queue lowering state heads (8→2 bit) and KV heads (4→2 bit) on demand, using GGA+PW's published gradient state cost, our gradient KV cost, and plain rival state coding (nearest + PW, every write). *Origin:* Leftover after our own head score (`Op`), dither, RSR, and write correction failed ablations (steps 376, 383). *Evidence:* Beats PM-KVQ @5 by +5.53 [2.52, 8.62] across 3 tasks at equal measured peak at `.50` (step 420), +1.99–2.93 on counters (step 442); ties @5 at `.60`. *User ask?* No—it is a mix of published parts with no novel score or codec.
- **Said cause:** Joint damage-per-byte ordering preserves quality; per-head write cadence (`W1` vs `W9`) trades counters format against maths/puzzles stopping. *Origin:* Steps 399d, 429, 443. *Evidence:* Refuted—the `.50` main-task lead is reach alone (+1.8 [-2.2, 5.8] inside @5's limit, pool202), `Og` ties naive fixed orders (`Ol`/`Ot`: 60.7/60.5/60.8, step 406), and the W1/W9 head split failed (steps 444, 446). *User ask?* No.
- **Bar:** Equal measured peak at `.50`/`.60` on 3 tasks (+ counters), ≥3.0 pp gain (1.9 pp counters). *Origin:* Charter + user 12-28/01-01. *User ask?* Yes, though `.50`/`.60` on Qwen leaves little precision room.
- **Current line:** Per-head W1/W9 splits (443–446) and loud-channel fixes (447). *Origin:* Counter W9 gain vs 8K loss; step 410f. *Evidence:* Both failed. *User ask?* Doubted (01-02 21:06).

### 3. What the Results Mean (M and U)
**Stands:** On-demand KV cuts + falling state beat PM-KVQ @5 at `.50` via reach (+5.53 pp) and on counters (+2.0–2.9 pp). Teacher-forced KL and own-text `log q - log p` (step 423) misorder answers whenever length moves. `W9` cuts KL 2.5–3× across 4 hybrids but loses -7.0 [-10.5, -3.5] on Qwen 8K `.50`.

**Given up:** Hand-set W1/W9 head splits (step 444: -7.88 vs W1; step 446: unmatched half-lives, read-timing failed); loud-channel state protection (step 447: KL .97, quiet channels carry the loss); `Op`, dither, RSR, write correction, per-text prices (steps 376, 383, 410, 416).

**Too-small tests (largest effect missed):** Step 415 (per-text schedule: ≤6.5/3.8 pp oracle); step 428 (KOR per-item: ≤4.8–6.7 pp); step 405 (W9 split: ≤5.24/3.06 pp); step 375 (Falcon head order: [-5.0, 6.0] pp); step 434 (KOR interaction: ≤5.29 pp).

**Never shown:** Any non-KL allocator; why `W9` lengthens Qwen 8K despite lower undone forgetting (step 430); whether precision allocation has room where low bits bind early.

**Room (M = 3.0 pp main, 1.9 pp counters):** On Qwen `.60`, `W4 − Og = -1.3 [-4.3, 1.6]` → **U < M (closed)**. On Qwen `.50`, keeping state at 8-bit gives `-2.50 [-5.50, 0.50]` (8K) and `-0.48 [-3.37, 2.16]` (KOR, step 432), oracle over 4 orders on finished texts = `+0.75 [0.12, 1.50]` (step 427), and on Falcon-H1R counters `exact state − SR = -0.32 [-1.29, 0.56]` (step 435) → **U < M** for state coding and finished-text ordering there. Only `W4 − Og = +6.0 [2.8, 9.1]` at `.50` remains (mostly wall-hits; inside-wall `+1.78 [-1.17, 4.72]`). At tighter caps (`.35–.40`) or Falcon-H1R reasoning, **U is unknown**—measured by exact-store ceilings below.

### 4. Untried Approaches Fitting the User's Words
- **On-policy decision-point sensitivity** (OnQ `2610.29378` principle, LoopKV `2611.04137`) & **non-KL margin/flip scores** (`OpenReview:34VlQmtqkM`, EAR `2605.02404`): never tested as a per-head allocator (step 423 averaged `log q - log p` uniformly). **In what follows.**
- **Length-inflation-aware byte pricing** (ThinKV `2510.01290`, ReCo `2608.04771`): pricing each cut by distortion plus `Δtokens × KV_bytes/token`. **In what follows.**
- *Set aside:* Literal OnQ weight QAT (weights fixed W4); token eviction/BreadthKV/Gossamer/ARKV (deferred by user 12-27/12-29); low-rank/pruning SPARE/FastRebase (user rejected widening menu 12-30/01-02); nested KV codes Downshift/Geodesia-KV (step 440: +0.10 [-0.47, 0.67]); multi-request pooling (deferred 12-28).

### 5. Line to Follow Now and First Tests
**Line:** Precision-allocation and state-codec gains appear exhausted on Qwen `.50`/`.60` because low bits activate too late to harm content and the remaining 6 pp gap is memory-wall truncation (rival: a non-KL score or tighter cap still unlocks ≥3 pp of precision gain); exact-store ceilings under saved and tighter-cap regimes will either open a binding testbed or close precision-only methods.

1. **Saved-output gap split (0 GPU-h, CPU):** On saved outputs of steps 408 (`W4`), 420 (`Og` `.50`), and 429 (`W1`/`W9`), compute the share of `W4 − Og` (+6.0 pp) where `W4` itself exceeds `Og`'s byte wall (irreducible truncation) vs finishes inside it (recoverable inflation), and compare `W9` vs `W1` entropy/`p(</think>)` at first divergence. *Kill:* Irreducible wall-hits ≥4.0 pp (leaving <2.0 pp < M). *Outcome:* If killed, close Qwen `.50` for M=3.0 and run Test 2; if ≥3.0 pp is inflation, run Tests 2 and 3.
2. **Exact-store binding ceiling (3–4 GPU-h):** Run `Og`, `Og + exact FP32 state`, and `Og + exact BF16 KV` (same walls/cuts, 128-token KV window) on (A) Qwen3.5-4B 8K maths+puzzles + KOR-logic (200+208 items, 1 seed) at cap **`.35`**, and (B) Falcon-H1R-7B ZebraLogic (100 items, 2 seeds, SR state code) at cap **`.50`**. *Kill:* Upper 95% CI <3.0 pp for both exact arms in a regime. *Outcome:* Any axis/regime with ≥3.0 pp room becomes the testbed for Tests 3–4; if none, stop and ask the user to widen scope.
3. **Non-KL on-policy + inflation-priced allocator (2–3 GPU-h, on Test 2's binding regime):** On 32 compressed self-generated rollouts, score each state/KV head by (a) top-10%-entropy margin erosion `E[Δmargin(y*)]` and (b) `(a) + λ·Δlength·b_KV` (λ fixed analytically by remaining cap/bytes-per-token, no hand-set cutoffs); contest against `Og` and `PM-KVQ @5` at equal measured peak (200 items × 2 seeds). *Kill:* Upper 95% CI vs `Og` <+3.0 pp. *Outcome:* Pass → replicate across KOR and second hybrid; kill → retire static per-head scoring.
4. **Dynamic state-codec isolation (2–3 GPU-h, only if Test 2 gives `exact state − Og ≥ 3.0 pp`):** Run `{W1, W9} × {nearest, SR}` plus a static post-cut-width control at equal bytes (100 items × 2 seeds) to separate width-transition jumps from steady-state writes. *Kill:* `exact state − best published < 3.0 pp`. *Outcome:* Kill closes Contribution 2; pass pins the exact failure mechanism for a codec fix.

### 6. Do Not Do Meanwhile
No more per-head W1/W9 splits, read-timing tweaks, loud-channel fixes, KL-variant prices, `.70`/`.80` Qwen sweeps, V <2-bit or key-row pruning, token-level/eviction runs, kernel-optimization detours, or weight QAT.

### 7. Report to the User Today
On Qwen3.5-4B at `.50` and `.60`, lowering state widths costs no accuracy and our current method `Og` is already within ~1.8 pp of uncompressed `W4` inside its memory wall, which is why recent write-rule and loud-channel fixes failed—there is less than 3 pp of precision-allocation room left there. We have not yet tried non-KL scores (on-policy high-entropy decision flips or length-inflation byte cost, related in spirit to OnQ `2610.29378` without retraining weights), and `Og` currently just combines GGA+PW's published costs with on-demand KV cuts. Next, we will split the `.50` gap on saved outputs (0 GPU-h) and run a 3–4 GPU-h exact-state/exact-KV ceiling at cap `.35` and on Falcon-H1R-7B to confirm where ≥3 pp of room actually exists before building a new score or codec.

If `.50`/`.60` on Qwen indeed leaves <3 pp of precision-allocation room, should we evaluate tighter memory caps (`.35–.40`) where low bits bind early, or allow actions beyond `{2..4}` KV / `{2..8}` state bit-widths?

Requirements:
- 2026-12-11 ("weight 는 그냥 최대한 최적으로 설정한 뒤에 거기에 맞춰서 KV 를 최적화..."): fixed W4 weights kept; OnQ weight QAT set aside.
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당..."): dynamic KV+state shrinking at fixed memory cap remains the goal.
- 2026-12-28 ("아니 나중에 확장할 일이지 지금할일이아닌데"): multi-request memory pooling set aside.
- 2026-12-28 ("우리만의 기여가 없음... 기존 state quant, kv dynamic quant 섞은거로 보일여지가 있다"): `Og` flagged as mixed existing parts, not a finished contribution.
- 2026-12-29 ("토큰 단위는 지금 규려할게 아니라니까"): token-level/KV-block units and BreadthKV kept out.
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한... score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법..."): Tests 2–4 target Contributions 1 and 2 directly.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해..."): Falcon-H1R-7B included in Test 2 ceiling and Test 3 replication.
- 2027-01-01 ("80%까지는 당장 재지 말고..."): `.70`/`.80` cap runs halted in Section 6.
- 2027-01-01 ("아직도 태스크는 수학 퍼즐이 다인가?"): KOR-Bench logic included in Test 2 and replication.
- 2027-01-02 ("ㄴㄴ v 내리는 거 하지마셈... 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지"): V <2-bit and menu-widening kept out of Tests 1–4 and put to user only if ceilings close.
- 2027-01-02 ("KL 말고 다른 방향으로 가능한지..."): non-KL margin-erosion and length-inflation scores put in Test 3.
- 2027-01-02 ("가장 느린 77개가 뭐지? 왜 휴리스틱하게 보이지" / "의미가 있나? 예전에 진행했던거 아닌가?"): hand-set 77/98 head W1/W9 splits retired in Sections 3 and 6.
- 2027-01-02 ("https://arxiv.org/pdf/2610.29378 onq 등 관련 긴출력 양자화 연구도 참고하고 있나?"): OnQ checked on the live web, weight-QAT part set aside, on-policy trajectory-divergence principle carried into Test 3 and reported to user.
