### 1. Goal, constraints, results, and what `facts.md` leaves out
The user wants a general, hardware-friendly, non-heuristic method for hybrid models that dynamically lowers KV (4→3→2 bit, per head K/V) and recurrent state (8→6→4→3→2 bit with the 8-write FP8 PW queue, per head) under a fixed memory cap (.50/.60), aiming at two concrete contributions (2026-12-30): **(1) score + search** and **(2) a state quantization method under falling precision**. The user ruled out accuracy labels in scores (2026-12-28), ending/length as the score criterion (2026-12-29), widening the menu/V at 1 bit (2027-01-02), token-level/eviction or shared pools (12-28/12-29), .70/.80 runs now (01-01), and standalone room checks without a causal hypothesis (01-02).

**Established:** At .50 equal measured peak, the joint queue (`Og`, GGA+PW state order, plain nearest+PW every write) beats PM-KVQ on fixed GGA+PW @5 by `+5.53 [2.52, 8.62]` across MATH, ZebraLogic, and KOR logic (`r5372`), driven by longer reach; on counters it leads by `+3.61 [1.79, 5.42]` (`r5476`) via delayed one-by-one KV cuts (`r5175`). Lowering state widths in `Og` costs no answers on main tasks or counters (`r5446`, `r5181`), and `Og` is already online (`prefix441.py`).

**Left out of `facts.md`:**
1. In `read430.txt` (8-bit, slow tenth), **every-write (`W1`)** evicts an 8-step-old write against current decay (`cosine(d, B) = 0.154`), giving positive net change (`r+s = +0.0031`) and slight state shrink (`<E,S>/|S|² = -0.042`), matching exact state in length (`1.014x`, 66.0 vs 67.4 right, `read429.txt`). **Once-in-9 (`W9`)** aligns decay and writes (`cosine = 0.956`), suppressing net updates (`r+s = -0.0012`) and losing `-4.5 [-8.8, -0.4]` vs exact state at 8-bit (`read429.txt`) and `-7.0 [-10.5, -3.5]` under falling widths (`r5424`), all via later endings (`right, both ended +0.46`).
2. In `read431.txt`, as width falls to ≤6 bit on the slow tenth, **W9 overtakes W1 in stalled forgetting** (`rho`: 6b `0.450 vs 0.329`, 4b `0.996 vs 0.791`, 3b `1.196 vs 0.896`, 2b `1.244 vs 0.942`). Meanwhile, on all heads at 3–2 bit, **W1 blows up** (`state error 6.2e13 / 2.6e16`) while **W9 stays bounded** (`0.45 / 3.29`).
3. On counters (`lost429.txt`, `r5206`), W9's falling-width gain (`+1.8` at .50, `+3.7` at .60) is keeping the program `+51/+99` lines longer (`both wrote +0.2/+0.9`, n.s.).

### 2. Cause of the two faces
**H1 (Best supported — Head-Speed × Width Regime Split):** One write rule for all heads is the mistake. In **slow heads** (half-life ≥2,472 tokens), time-aligned block flushing (`W9`) pairs nearly cancelling decay and writes (`cosine 0.956`), so the net step falls below the quantization grid and stalls decay—worsening as widths fall (`read431.txt`) and delaying `</think>` on maths/puzzles (`read429.txt`). `W1` breaks that alignment by lagging the evicted write 8 tokens behind decay (`cosine 0.154`), preventing stall at zero extra bytes. In **fast/medium heads** (90% of heads), updates are large relative to the grid so `W9` does not stall, whereas `W1`'s 9× more frequent matrix re-encoding injects 5–10× more state/read error (and low-bit runaway), breaking counter program tracking.

**H2 (Rival — Uniform Fidelity / Accidental Shortening):** `W9` is uniformly more faithful and `W1` wins on maths/puzzles only through global shrinkage/early stopping, or slow heads also carry counter tracking so no head split can separate the two faces. Already weakened by `read429.txt` (`W9` loses `-4.5` *below exact state*, while `W1` matches exact state).

**Separating predictions:** Putting `W1` on slow heads and `W9` on the rest (`H_sw`) keeps `W9`'s counter gain and `W1`'s maths/puzzles accuracy under H1, while reversing the split (`H_rev`) loses both. Under H2, `H_sw` fails on at least one axis and does not beat `H_rev` on both.

### 3. Method, M & U, and the ONE test to run first
**Method (Zero-Byte Regime-Split Write Rule):** Same 8-slot FP8 PW buffer, same `Og` cut schedule, zero extra bytes. Each head $h$ runs `W1` (sliding every-write flush) if in the stalling regime, else `W9` (block flush every 9 writes). In the first test, the stalling set $S$ is the **calibration slow tenth** (77 heads, half-life ≥2,472 tokens, directly from `read430.txt` and `2612.29580`—zero new constants); if it passes, $S(b_h)$ generalizes without any threshold to heads where calibration $\rho_h^{\text{W9}}(b_h) > \rho_h^{\text{W1}}(b_h)$ (or $r_h^{\text{W9}}+s_h^{\text{W9}}<0$ at 8-bit).

**M and U:** Bars $M = 1.9$ counter lines and $M = 3.0$ maths/puzzles points. From `r5206`/`r5190`, over `Og` (all-W1) on counters, $U \approx 3.4$ (.50) and $5.6$ (.60; point `+3.71 [1.85, 5.58]`, above $M$). Over `Of` (all-W9) on 8K maths+puzzles .50 (`r5424`), $U \approx 7.0$ (CI `[3.5, 10.5]`, above $M$). Over `Og` on maths+puzzles alone, $U < M$ (`r5446`, `read429.txt`): the prize is strictly dominating both uniform rules at equal bytes.

**ONE first test (~6–8 GPU-h of 70 left):** 2×2 head-split crossover on Qwen3.5-4B (`Og` schedule, 100 slots, same seeds): reuse `Og` (all-W1) and `Of` (all-W9) on file; run **`H_sw`** ($S\to$W1, $F\to$W9) and **`H_rev`** ($S\to$W9, $F\to$W1) on counters (.60 and .50, 100 texts) and 8K maths+puzzles .50 (200 items × 2 draws).
- **Kill rule:** Kill per-head write-rule mixing if `H_sw - Og < +1.9` (or 95% CI includes 0) on counters .60, OR `H_sw - Of < +3.0`, OR `H_sw - Og <= -3.0` (CI < 0) on 8K maths+puzzles.
- **If pass:** Generalize to width-dependent $\rho_h^{\text{W9}}(b_h) > \rho_h^{\text{W1}}(b_h)$, then test on KOR logic and Falcon-H1R-7B. **If killed:** Close Contribution 2 on Qwen under this menu and report the ceiling to the user.

### 4. What NOT to do, `owed.md`, and wrong earlier decisions
**Do not run now:** More allocation-order or KL/agreement score sweeps (closed by steps 406/427/432); .70/.80 or V<2-bit runs (barred by user); Nemotron answers (fails uncompressed gate); FP32 carry or rolling-write kernels (`R1` lost `-17.4`, step 432 showed no state-width cost on main tasks).
**`owed.md`:** None blocks this 2-arm test (`owed 83` triggers at >4 counter arms; `106`/`107` govern KV timing claims only). Retired as moot: `25` (SP retired), `35` (Falcon state code closed by steps 345/435), `44` (Nemotron failed gate), `49`/`58` (.70/.80 paused), `97` (superseded by step 430). `93` waits for any future score test.
**Wrong earlier decision:** Step 399d (`decided.md` 01-01 11:47) tested only uniform all-W9 vs all-W1 and discarded periodic flushing globally despite opposite regimes in slow vs fast heads (`read431.txt`).

### 5. Prior work, strongest baseline, and user question
**Nearest published work (opened):** **PACE** (`2610.29545`) and **LeapQuant** (`2609.38166`) use one uniform periodic flush across all heads at static widths—missing per-head sliding/periodic mixing and the low-bit slow-head stall reversal. **Cannot Forget, Cannot Stop** (`2612.29580`) diagnoses bf16 slow-head stalling and fixes it with FP32/stochastic rounding, not zero-byte sliding-window desynchronization (`W1`) under falling 2–8 bit precision.
**Strongest existing method:** PM-KVQ on fixed GGA+PW @5 is in our comparison and beaten at .50 (`+5.53`). **Downshift** (`2612.18060`, on-demand KV demotion on fixed @5 state, equivalent to our `Oa`/`F4`) is not yet named in the main table; it comes after this test because `Oa`/`F4` are already measured (`r5228`, `r5213`), showing our falling state leads by `+10.0` via reach on Qwen, while the write-rule split is the open lever for Contribution 2.

**Question for the user:** If the per-head write-rule split fails its kill bar, should we conclude with the coupled on-demand joint queue as the main contribution, or add a long-output content task (like counters) to the main benchmark alongside maths, puzzles, and KOR logic?

Requirements:
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법"): targets Contribution 2 directly with a zero-byte per-head write rule for falling state widths.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해"): schedules Falcon-H1R-7B validation immediately if the Qwen crossover passes.
- 2027-01-01 17:38 ("80%까지는 당장 재지 말고"): drops `owed 49` and `58` and keeps tests at .50/.60.
- 2027-01-01 18:03 ("every main comparison carries KOR logic"): puts KOR logic in the immediate follow-up if the kill bar passes.
- 2027-01-02 02:10 ("ㄴㄴ v 내리는 거 하지마셈 ... 방법적인 개선으로 해야지"): keeps the exact fixed width menu and zero extra bytes.
- 2027-01-02 15:57 ("관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임"): replaces standalone room checks with a causal 2×2 test derived from `read430`/`read431` and the PACE/LeapQuant/`2612.29580` gap.
