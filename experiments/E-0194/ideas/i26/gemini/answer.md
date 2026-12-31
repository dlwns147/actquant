### 1. User Goal, Exclusions, and What the Records Establish vs. Leave Out

The user wants a principled, non-heuristic method for **fixed-memory dynamic joint KV + recurrent-state mixed-precision allocation** as output grows, generalizing across hybrid architectures (GatedDeltaNet, Mamba-2), with three target contributions: (1) an effective, efficient score and search, (2) a state quantizer for falling widths, and (3) other points distinct to this setting. Ruled out: hand heuristics, token-position/KV-block units, eviction, added forgetting, error feedback, state >8 bit, head grouping, forced-ending metrics, and claiming published parts as ours.

**Established:** Periodic folding (once per 9 writes) cuts KL across all four hybrids (Qwen3.5-4B, Nemotron-3-Nano-4B, Falcon-H1-Tiny-R-0.6B, Falcon-H1R-7B). The stored-path price matches exact-state single-cut KL at rank 0.994–0.997 on H1R and sits at the single-cut queue ceiling (`M2/SP = 0.980`, `MJ/SP = 0.999`, `r4386`). On H1R natural texts, 70.8% of queue KL is the uncut starting codes, 94.8% of that is the 8-bit state, and 99.4% of that is the **matrix code**, not the FP8 write queue (`r4398`, `r4419`, `r4440`).

**Left out of `facts.md` (from `results.jsonl`):**
- On H1R **counters**, starting codes are only 7.6% of KL (state cuts 60.3%, KV cuts 25.7%, `r4398`); the 70.8% share and 27.5× growth are on **natural texts**.
- On Qwen counters, `GGA` head order ties our price (`W/G = 1.001` KL, `W - G = +0.41` lines, `r4334`, `r4351`); on Tiny-R, `SP/G2 = 1.100` (`r4276`).
- On Qwen (`r4095`), the uncut 8-bit state is already 15.6% (4K) and 26.4% (8K) of queue KL, while state cuts are 17.7% / 9.6%.
- Qwen's step 344 attribution and rival leads (`r4404`, `r4427`) still contain the prompt-state rounding bug (re-running in step 355) and rivals without the fill rule (owed 1).

**Unexplained:** Why an 8-bit state matrix produces large KL that grows 27.5× along natural text and barely shrinks with bits on H1R; and whether Qwen's 1.72-line cut loss is an irreducible codec floor or mispriced lowered-prefix cuts (owed 25).

---

### 2. Competing Root Causes

For H1R's 8-bit matrix KL (growing 27.5×, flat with bits):
- **H1 — Clipping / rank-1 scale mismatch (best supported):** The matrix codec uses `s = sqrt(mean|x|_row * mean|x|_col)` with one refit and clipping. On Mamba-2 natural text, heavy-tailed/outlier entries exceed the L1-mean-derived clip threshold at every 9th fold. Because clipping error depends on the clip threshold rather than bit width, it barely shrinks with more bits; because clipping always pulls outliers toward zero, the signed bias accumulates coherently across folds, driving the 27.5× growth.
  - *Predicts:* Unclipped 8-bit absmax scale cuts KL by `>= 4×`, whereas 12-bit with the same clipped scale stays `> 0.5×`.
- **H2 — Coherent nearest-rounding build-up across folds:** Even without clipping, nearest rounding stalls decay and accumulates coherently over folds (`2611.01864`, `2612.29580`).
  - *Predicts:* 12-bit (16× smaller step) cuts KL by `>= 5×`, periodic reset to exact state (`rs`) collapses the 27.5× growth, and unclipped 8-bit scale does not help (or hurts by widening the grid).
- **H3 — Harness mismatch (`nx`):** Coding the 9th write differently from Qwen's engine (`nx`, `B` in BF16; owed 36).
  - *Predicts:* `NX` alone cuts KL by `>= 2×`.

For Qwen's 1.72-line cut loss: **C1 (codec floor at 2–3 bit)** predicts lowered-prefix marginal prices change the queue negligibly; **C2 (lowered-prefix interaction, owed 25)** predicts marginal KL from the lowered store reorders late cuts by `>= 10%` KL.

---

### 3. The ONE Test First, Ceiling (M, U), and Resulting Solution

**Owed before this test:** None—this test *is* owed 35 (`matrix` branch) + owed 36 (`nx`, `rs`), runnable on Slurm now (`hy348.py`, ~4.8 GPU-h total) while step 355 finishes on gs14. **Retired owed items:** 19 (KV rate flat), 35-writes (closed by step 345), 26/30 (Nemotron KOR too short; H1R uncoupled answers invalid), 8/12/13 for content (retired by step 318).

**First test (`hy348.py`, H1R-7B, 8 texts, 8K, uncut 8-bit state, exact KV & prompt, KL logged per 1K-token bin):**
1. `Base`: current 8-bit matrix (`sqrt(mean|x|_row * mean|x|_col)`, 1 refit, clipped, nearest, fold every 9) + FP8 queue.
2. `NX`: `Base` with 9th write exact, `B` in BF16.
3. `Unclip-Row`: 8-bit nearest, per-row absmax `s_r = max_c |S_{r,c}| / 127` (zero clipping, zero refit, half the scale bytes of row+col).
4. `Unclip-RC`: 8-bit nearest, rank-1 `s_r s_c` rescaled by `max_{r,c} |S_{r,c}| / (127 s_r s_c)` (zero clipping, same bytes as `Base`).
5. `B12`: `Base` with the **same clipped scale** at 12 bit (`q_max = 2047`).
6. `RS16`: `Base` reset to exact matrix every 16 folds (144 tokens).

**M and U (`gap.md`):**
- `M`: `>= 20%` total queue KL drop (`<= 0.80`) on hybrids; `+2.0` right lines on Qwen counters.
- `U` (H1R KL): `0.708 × 0.948 × 0.994 = 0.667` (66.7% of queue KL, `r4398`/`r4419`/`r4440`) `>> M`.
- `U` (Qwen counters): total `EE - G = 3.18 [1.88, 4.43]` (`r4432`); state-8-bit alone `1.20 [-0.22, 2.59]` (not resolved vs `M = 2.0`, provisional until step 355); matrix codec covering start + cuts `U = 2.92` (up to `4.43`) `> M`. Lowered-prefix pricing `U` is **unknown** (owed 25 unmeasured).

**Kill & Next Step:**
- `NX / Base <= 0.50` -> fix `nx` first, re-measure starting share.
- **H1 wins** (`Unclip-Row` or `Unclip-RC <= 0.25` and `B12 > 0.50`) -> **Solution (Contribution 2):** width-adaptive analytical scale for falling widths—exact per-row absmax at 6–8 bit (eliminating clipping drift) transitioning by closed-form Gaussian/Laplace rate-distortion clip `c*(b, kurtosis)` only at 2–4 bit where rounding variance exceeds clipping, zero hand constants. Test on H1R, Qwen, Nemotron queues.
- **H2 wins** (`B12 <= 0.20` and `RS16 <= 0.30`, `Unclip > 0.70`) -> test zero-overhead 6–8-bit unbiased rounding as baseline codec (published), then run **owed 25** (lowered-prefix marginal pricing on H1R + Qwen) for Contribution 1.
- **All arms `> 0.70`** -> 8-bit matrix codec lever is dead on H1R; run **owed 25** next and ask the user about the 8-bit ceiling.

---

### 4. What NOT to Do Now & Wrong Earlier Decisions

**Do not run now:** (1) H1R or Qwen answer runs (H1R needs ~22 seeds, `r4377`; Qwen awaits step 355); (2) write-queue format sweeps (writes are 3.4% of KL); (3) more exact-state single-cut prices (at ceiling 0.980–0.999); (4) K-centering work on the main hybrid line (keep owed 41 as a tiny isolated verification).

**Wrong earlier decisions:** (1) Porting GGA's 4-bit clipped rank-1 scale to 8-bit Mamba-2 without checking its 8-bit floor; (2) running Qwen tables before the prompt-path audit; (3) comparing H1R SP vs G2 answers without shared-prefix forking (`r4369` diverged at token 1,221 before the first unlike cut at 5,894).

---

### 5. Literature Check & Question for the User

**Nearest published work (opened):** `arXiv:2610.15139` isolates scale-state feedback in linear-attention/SSM states (yoking scales to FP removes norm blow-up, leaving 2/3 of NLL loss) but does not study falling widths or dynamic joint KV caps. **PACE** (`2610.29545`) and **ReplaySSM** (`2610.13778`) use periodic folding with fixed widths and no KV co-allocation. **LoReS** (`2611.01864`) and `2612.29580` use stochastic rounding without dynamic joint allocation.

**Strongest existing method on file:** **PM-KVQ (`2505.18610`) on a GGA+PW (`2610.39931`) state**. It is in our comparison, except Qwen counters still need it under the same fill rule (owed 1) and repaired prompt (step 355). It does not come first today because step 355 is already running and the 4.8 GPU-h H1R matrix diagnosis decides whether our 8-bit state codec itself is broken before spending more GPU-h on full rival tables.

**Question for the user:** If unclipping the 8-bit matrix fails to remove Falcon-H1R-7B's starting-code loss, may the dynamic state start above 8 bit (e.g., 12–16 bit) before memory fills, or must the 8-bit ceiling stay fixed across all hybrids?

---

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): All proposed diagnostics and solutions target dynamic lowering of KV and state under one fixed memory cap.
- 2026-12-27 ("아 그래서 8비트 pw를 상한으로 두고 하라 했잖아"): Test arms keep the 8-bit + PW starting ceiling (B12 is diagnostic only) and defer any ceiling change to a direct question for the user.
- 2026-12-28 ("아니 문제설정이랑 실험 결과랑 상관없이 아직 우리만의 기여가 없음 내말은 방법같은거에" / "휴리스틱은 좀 치우고"): Proposes a non-heuristic, analytical width-adaptive scale (Contribution 2) or lowered-prefix marginal pricing (Contribution 1) rather than claiming published parts or hand-tuned knobs.
- 2026-12-29 ("토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까"): Keeps units at state head and KV head's K/V; excludes token-position schemes and eviction.
- 2026-12-30 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. 다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점"): Directly maps H1 to Contribution 2 (falling-width state quantizer) and H2/owed 25 to Contribution 1 (score/search).
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): Prioritizes diagnosing and fixing the Falcon-H1R-7B Mamba-2 failure so the resulting codec/score generalizes across hybrid architectures.
- 2026-12-31 ("왜 계속 원본이랑 다르게 구현된게 많지? 그냥 처음부터 다시 확인해봐"): Includes the `NX` control (owed 36) in the first test and waits for step 355 before trusting Qwen answer tables.
