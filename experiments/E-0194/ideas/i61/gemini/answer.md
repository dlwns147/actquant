### 1. What the user wants, ruled out, and doubts
From [user_words.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i61/gemini/user_words.md) and [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i61/gemini/CHARTER.md) (later words replacing earlier ones), the goal is a general, theory-grounded method for **hybrid models** (GatedDeltaNet and Mamba-2 families) that, under a **fixed runtime memory cap** (`.50` and `.60` of unlowered KV4 + 8-bit state + PW + 128-token exact window), dynamically shrinks KV (per head, `{4,3,2}` bits) and recurrent state (per head, ceiling 8-bit + PW) as output grows, with AWQ W4 fixed. The aimed contributions (2026-12-30) are: **(1)** an effective, efficient **score and search** of our own for dynamic KV+state mixed precision; **(2)** an effective, hardware-friendly **state quantization method** under dynamic mixed precision; and **(3)** properties particular to this goal—judged on natural outputs across MATH, ZebraLogic, and KOR-Bench logic (plus counters) at equal measured peak memory.

**Ruled out:** W/KV joint optimization; FP16 state starts; widening the menu (e.g., V below 2 bits); token-position/eviction units (BreadthKV) and shared multi-request pools for now; head grouping; accuracy/labels in the score; forced-end scoring; heuristic added forgetting or scoring by non-termination alone; `.70`/`.80` caps now; reporting peaks or side checks as progress. **Doubted (2027-01-02):** whether gradient/KL closeness scores are the last word, and why Contribution 1 appears to have no room left.

### 2. Approaches, scope limits, and unrun kinds
1. **Closeness / output-distribution scores (gradient, Fisher, KL, JSD, stored-path, surrogate search — GGA+PW, STEPQuant, PM-KVQ, MultiAlloc, LoopKV, AMQ, SaturQ):**
   Run extensively across Qwen3.5-4B, Nemotron-3-Nano-4B, Falcon-H1-Tiny-R, and Falcon-H1R-7B ([results.jsonl](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i61/gemini/results.jsonl)). Our joint queue using published GGA head costs (`Og`) beats PM-KVQ+@5 at `.50` by **+5.53 [2.52, 8.62] pp** across MATH+Zebra+KOR at equal measured peak (step 420) and **+2.93 [1.47, 4.39] pp** on counters (step 442), driven by longer reach and delayed KV cuts. Stored-path prices beat GGA in teacher-forced KL (-10% to -35%), yet lose or tie in answers (step 383: `Op - Og = -3.75 [-6.6, -0.9]` at 8K+16K; step 398c H1R counters `-0.92 [-1.78, -0.10]`). Direct KL search hits a floor (.972–.998 of `X`, step 294).
2. **Geometric / decay / key-energy scores (DAMP, SPARE, Observability Gramian, MixKVQ, TaSQ, PN-Mix):**
   Decay-band cuts and key-row pruning were run on Qwen (steps 219–223, 279–292); row pruning was doubted as a detour and still faces the same `.50`/`.60` cut ceiling.
3. **State codecs & write rules (PACE, LeapQuant, BDR, LoReS/LinQuant, Weyl/SR, RSR, write correction):**
   Run on Qwen and Mamba-2 hybrids. Periodic folding (`W9`, once in 9 writes) cuts KL 58–70% and gains **+3.50 to +3.71 pp** on Qwen counters (steps 399b, 399d), yet loses **-7.0 [-10.5, -3.5] pp** on 8K MATH+Zebra (steps 399d, 429). Stochastic rounding closes H1R counters to exact (`-0.32 [-1.29, 0.56]`, step 435), yet raises Qwen KL 1.6×–26× (step 373).
4. **Kinds nobody here has run:**
   - **Top-k decision-margin / rank-flip scores** (EAR `2605.02404`, Composable Margin `OpenReview:34VlQmtqkM`), measuring argmax/margin crossings rather than full-vocab KL.
   - **Closed-loop length-aware pricing** (bytes freed minus KV bytes of induced length inflation; ThinKV `2510.01290`, ReCo `2608.04771`).
   - **Per-head write-rule + precision joint allocation** (choosing `W1`/`W9`/rounding per head jointly with width at equal bytes).
   - **Online low-rank subspace recycling / vector quantization** (FastRebase `2612.28739`, LoopVQ).

**Results whose scope is too small for the conclusion they would support (with largest showable effect):**
- **Qwen `.60` tables (steps 384, 407, 409):** `W4-alone - Og = -1.3 [-4.3, 1.6]`, `nothing-lowered - Og = -1.17 [-4.08, 1.75]`. Largest effect any score can show at `.60` is **≤ 1.75 pp**—too small to judge scores.
- **Qwen `.50` inside-the-wall ceilings (steps 407, 422, 432, 399c) & H1R `.50` counters (step 400):** `nothing-lowered - Og` is **+1.06 [-1.44, 3.59]** (3 tasks) and **+1.02 [-0.23, 2.25]** (Qwen counters); `state-at-8b - Og` is **-2.50 / -0.48** (step 432). Because `Og` keeps 72/77 slow heads at 8 bit until token 6,656 and none at 4 bit before 9,984 (step 431), pure bit-width reordering at `.50` can show at most **~1.8–3.6 pp** on content. Step 427 (`+0.75 pp` oracle) bounded only four similar orders on finished texts.
- **Nemotron answers (steps 322, 323 L) & H1R puzzles/KOR (steps 328, 335):** Nemotron room `U - P4` is **1.3–1.5 pp**; H1R KOR room is **-2.2 pp**; H1R puzzles need ~22 seeds for 3 pp.
- **Teacher-forced KL runs (steps 294–387):** Step 387 proved KL orders plans opposite to answers (`Og` has 1.7×–2.2× KL of `Op` yet wins answers; `W9` has 0.4× KL of `W1` yet loses 8K MATH+Zebra by 7 pp).
- **Step 443 (`Ch - Cc = -3.87 [-6.29, -1.47]` on counters `.60`):** 1 draw, 1 task; cannot yet establish whether per-head `W1`/`W9` avoids `W9`'s `-7.0 pp` reasoning loss.

### 3. Problem most worth solving now, cause, and rival
**Problem:** At `.50`/`.60`, bit-width ordering alone has ≤ 1–2 pp of content room left, whereas **state write cadence (`W1` vs `W9`) and rounding (nearest vs SR)** create the largest open, equal-byte gaps: on Qwen, `W9` beats `W1` by **+3.71 pp** on counters while losing **-7.0 pp** on 8K MATH+Zebra (and even uncut `W9` loses **-4.5 pp** to exact state, step 429). Solving how to **score and allocate each head's write rule alongside its width** using a non-KL criterion directly delivers both Contribution 1 and Contribution 2.

**Cause (supported by steps 430, 431, 443):** In slow heads, `W1` applies decay and write 8 tokens out of phase (`cos = .15` vs `.93` in rolling `R1`), keeping net updates large enough to round fairly, whereas `W9` batches 9 steps so decay and write cancel before rounding—suppressing net updates and delaying reasoning closure. Conversely, in fast/medium heads, `W1` re-rounds the matrix 9× as often, eroding structured state tracking. Step 443 confirms head selectivity (`Ch - Cc = -3.87 pp`).

**Rival account:** `W9`'s `-7.0 pp` reasoning loss and `+3.7 pp` counter gain come from the same global 9-step matrix lag (not separable head subsets), so no per-head split can hold both gains at once.

### 4. The one separating observation
**Design:** On Qwen3.5-4B (W4, exact prompt, 128-token KV window, rotated KIVI+signs, `Og` width queue, 100 slots), compute two **label-free, non-KL** per-head scores for switching head `h` from `W1` to `W9` over 24 calibration texts (8 MATH, 8 Zebra, 8 counters; 4,096 exact-prefix tokens):
1. **Net-update suppression `S_upd(h)`:** mean increase in step-wise lost net update `1 - ⟨ΔS_actual, ΔS_exact⟩ / ‖ΔS_exact‖²` under `W9` minus `W1` at `Og`'s widths (step 430/431 formula).
2. **Top-2 margin-flip rate `S_flip(h)`:** fraction of tokens where `W9 - W1` first-order perturbation to the top-2 logit margin exceeds `0.5 × (z_(1) - z_(2))` (closed-loop decision stability, not full-vocab KL).

Rank all 768 heads by standardized `S_upd(h) + S_flip(h)`. Run **four equal-byte arms** (identical `Og` width schedule and memory wall) on **8K MATH+Zebra `.50`** (200 items × 2 seeds), **counters `.60`** (100 texts × 2 seeds), and **KOR-Bench logic `.50`** (208 items × 1 seed):
- **`W1`:** all 768 heads every-write (`Og`).
- **`W9`:** all 768 heads once-in-9 (`Of`).
- **`H_nonKL`:** top `K = 192` heads (quartile) kept at `W1`, remaining 576 at `W9`.
- **`H_KL` (control):** `K = 192` heads with smallest `W1/W9` stored-path KL penalty kept at `W1`, rest at `W9`.

**Unrun approaches:** Margin-flip and net-update-suppression scoring are tested directly inside `H_nonKL`; pure bit-width margin-flip/length pricing at `.50`/`.60` is set aside because `nothing-lowered - Og` is only `+1.06 pp` inside the wall (step 422); FastRebase/LoopVQ are set aside because rotated/basis state codecs failed on Qwen (2.2×–6.3× KL, step 322d) and Tiny-R (10–25× KL, step 323) and add non-hardware-friendly QR/codebook ops.

**M, L–U ([gap.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i61/gemini/gap.md)), and stopping numbers:**
- **M = 3.0 pp.**
- **Counters `.60` over `W1`:** `L = 1.85`, `U = 5.58 pp` (`Of - Og = +3.71 [1.85, 5.58]`, step 399d; `exact - W1 = +4.21 [1.77, 6.58]`, step 399b; `Gp = +4.1`, step 443). **8K MATH+Zebra `.50` over `W9`:** `L = 3.5`, `U = 10.5 pp` (`Og - Of = +7.0 [3.5, 10.5]`, step 429).
- **Ends rival (adopt `H_nonKL`):** `H_nonKL - W1 ≥ +2.5 pp` (95% CI > 0) on counters, `H_nonKL - W9 ≥ +5.0 pp` (within 1.5 pp of `W1`) on 8K MATH+Zebra, KOR loss ≤ 1.0 pp, and `H_nonKL - H_KL ≥ +2.0 pp` on the combined margin.
- **Ends per-head `W1`/`W9` allocation:** `H_nonKL - W9 < +3.0 pp` on 8K MATH+Zebra or `H_nonKL - W1 < +1.5 pp` on counters.
- **Ends non-KL score over KL:** `H_KL` matches or beats `H_nonKL` within 1.5 pp on both axes.
- **Cost:** ~1.5 GPU-h calibration + ~10 GPU-h evaluation (~11.5 GPU-h total on L40S/Slurm).

### 5. Parallel work and user question
**Beside this run:** (1) Compute `S_upd(h)` and `S_flip(h)` for nearest vs stochastic rounding and `W1` vs `W9` on Falcon-H1R-7B and Nemotron-3-Nano-4B (~4 GPU-h) to test whether the same non-KL criterion predicts the opposite optimal rounding across hybrid architectures without step 380's KL blow-up; (2) port the page pool (step 413) to the Mamba-2 engine (`eng322d`/`eng323`, ~3 GPU-h) so Falcon-H1R-7B reports true equal-measured-peak numbers.

**Question for the user:** Because dynamic precision cuts alone lose at most ~1–2 points inside the `.50`/`.60` memory wall on Qwen3.5-4B, should we keep `.50`/`.60` and focus Contribution 1's non-KL score on choosing each head's write rule (`W1`/`W9`/rounding) with width, or also test tighter caps (`.35`–`.40`) where bit-width cuts bind early?

Requirements:
- 2026-12-19 "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨": met by testing equal-byte `W1`/`W9` per-head write rules and setting aside QR/codebook codecs.
- 2026-12-24 "정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥": met by keeping the dynamic joint KV+state queue (`Og`) at fixed peak memory.
- 2026-12-26 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": met by evaluating natural answers only, no forced-end deadlines.
- 2026-12-28 "정답률을 직접 사용하는방법이잖아" / "그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지": met by using label-free, mechanism-derived scores (`S_upd`, `S_flip`), with accuracy as verdict only.
- 2026-12-29 "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": met by excluding added forgetting and judging on both reasoning and counters.
- 2026-12-29 "토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까": met by keeping per-head state and KV units only.
- 2026-12-30 "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": met by uniting a non-KL score (Contribution 1) with per-head dynamic write-rule state quantization (Contribution 2).
- 2026-12-31 "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임": met by the parallel Falcon-H1R-7B and Nemotron-3-Nano-4B non-KL rounding/cadence check and page-pool port.
- 2027-01-01 "80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?" & "아직도 태스크는 수학 퍼즐이 다인가?": met by staying at `.50`/`.60`, including KOR-Bench logic in the deciding test, and asking the user before testing tighter caps.
- 2027-01-02 "ㄴㄴ v 내리는 거 하지마셈 ... 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지": met by keeping the `{4,3,2}` KV and `{8,6,4,3,2}` state menu unchanged.
- 2027-01-02 "KL 기반이면 결국 gradient 로 근사하는 방향아닌가? 아예 다른 방향은 잘 안되나?" / "왜 기여 1이 여지가 없는 거지": met by proving why bit-width-only scores hit a 1–2 pp ceiling at `.50`/`.60` and testing two non-KL scores (`S_upd`, `S_flip`) against a KL control (`H_KL`) where a 4–7 pp gap exists.
