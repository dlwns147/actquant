### 1. User Goal, Limits, and What the Results Establish
The user wants a general, theory-grounded method for **hybrid models across architectures** (GatedDeltaNet, Mamba-2) that dynamically lowers recurrent-state and KV-cache precision together as output grows under a fixed runtime memory cap (`.50`, `.60`). They expect three contributions: (1) an effective, efficient joint score and search, (2) a state quantization method for dynamic mixed precision, and (3) what distinguishes this setting from prior work. They explicitly reject heuristics, added forgetting / termination-based scores, accuracy inside the score, head grouping, token-level/eviction work now, forced-ending metrics, slow judge-scored tasks, and claiming utilization gains over static baselines as a methodological contribution.

**Established:**
- **Stored-path state price (SP)** matches measured single-cut FP32 KL on Falcon-H1R-7B (rank 0.996 at 4-bit, 0.995 at 2-bit vs GGA 0.969/0.944, matching the 0.991–0.992 split-half ceiling; `r4356`) and Nemotron-3-Nano-4B (0.995; `r4211`). In real gradual 8K `.50` queues on H1R, SP beats GGA's head cost by `0.709 [0.645, 0.746]` (`r4340`), split roughly evenly between head order (`0.904`/`0.818`) and width counts (`0.889`/`0.805`; `r4361`).
- **Fold-once-in-9 writes** transfers across all four tested hybrids (`r4120`, `r4131`, `r4203`), while dynamic `(bits, slots)` is retired for content (`r4072`). State and KV cuts add in KL within 3–5% (`r4095`, `r4150`).

**Left unexplained (and under-emphasized in `facts.md`):**
- On Qwen3.5-4B, **KV cuts carry 66.4% (4K) and 66.3% (8K) of queue KL**, while state cuts carry only 17.7% / 9.6% (`r4095`). Yet **single-cut FP32 KV KL has never been measured on any hybrid** (Nemotron/Tiny-R checked BF16 rank only, where the BF16 floor distorted cheap heads 55× in `r4202`), and H1R's KV share and state–KV exchange rate have never been measured at all.
- At 2-bit state on H1R, SP's summed price is **21× too high** (26.3 vs 1.26 measured; top 20 heads hold 92% of price vs 49% of measured KL; `r4356`), risking mispriced 2-bit state cuts against KV cuts.
- In H1R `.50` answers (`r4369`), SP (`71.6%`) trails G2 (`77.1%`, `-5.5 [-13.8, 2.8]`) and barely leads P4 (`67.0%`, `+4.6 [-5.5, 14.7]`), while uncompressed is `70.6%` (`r4352`).

---

### 2. Competing Causes of What Stands in the Way
Why does SP's 29% KL win over G2 not appear in answers, and where is real headroom left?
1. **H1 (Unpaired sampling noise + low answer room on H1R):** Under temperature 0.6 and unaligned batches, SP and G2 texts diverge at median token **1,221**, whereas their plans first differ at token **5,894** (and 98.7% of SP's KL gain occurs after token 4,096). All 77 right uncompressed puzzle answers fit inside P4's reach (`r4352`); P4 loses 18 and wins 14—redraw noise (`±10 pp` CI on 109 items) swamps the signal. Predicts step 335 (3 more uncompressed samples) will show high single-seed flip rates, and greedy/batch-locked replay up to token 5,894 will collapse the `-5.5` point reversal.
2. **H2 (KV price miscalibration + small state-head share):** State head order alone moves `<10%` of total KL on H1R at SP's width mix (`0.904`) and `~10–18%` of Qwen's KL (`r4095`), whereas KV carries `~66%` on Qwen and its first-order squared-segment price is unverified in FP32 (and faces a 21× state overshoot at 2-bit). Predicts measuring single-cut FP32 KV KL will either expose a level/rank error (`M_joint / SP <= 0.90`) or prove the additive price is already near ceiling.
3. **H3 (KL does not order answers):** Predicts KL gains systematically fail to track answers even when KV is priced accurately and noise is controlled. Weakened by Qwen counters (`r4334`, `r4351`), where GGA and SP tied in answers (`+0.41`) *and* tied in KL (`1.001`).

**Best supported:** **H1 + H2.** State-head pricing is already at the measurement ceiling (`0.995–0.996`); the unmeasured bottleneck is the KV side and the state–KV level calibration, while H1R's 1-seed answer test is confounded by pre-divergence batch drift.

---

### 3. Next Deciding Test (Run First)
**Measure single-cut FP32 KV KL and the full measured-KL joint queue (`M_joint`) on Qwen3.5-4B and Falcon-H1R-7B** (completing step 333's 3-bit state pass alongside it).
- **Exact specification:** On the same 8 FP32 calibration texts per model used for state pricing (exact prefix, `embedding_multiplier` intact on H1R), quantize one KV unit `(layer, kv_head, K or V)` at a time from 4-bit to 3-bit and to 2-bit using the exact deployed KIVI-g128+rotation codec (Qwen: `8 × 4 × 2 = 64` units × 2 widths = 128 passes; H1R: all `L_attn × H_kv × 2` units × 2 widths). Record per-token FP32 KL `d_meas(u, b)` against the exact 4-bit KV baseline, and compare against our current first-order KV price `p_kv(u, b)`. Also run `KV price × {4, 1, 0.25}` on H1R's 8K `.50` real queue (8 unseen texts).
- **Arms (real gradual queues, 8 unseen texts, 8K `.50` on H1R; 4K & 8K `.50` on Qwen):**
  1. `SP`: current joint queue (SP state + first-order KV).
  2. `M_state`: measured single-cut FP32 state KL + first-order KV (step 333).
  3. `M_joint`: measured single-cut FP32 KL for **both** state and KV (Kotlar/LoopKV oracle ceiling).
  4. `SP_cap2b`: `SP` with 2-bit state prices capped/calibrated only if `M_state / SP <= 0.92` due to the 21× 2-bit overshoot.
- **M and U:** `M = 10%` real-queue KL reduction (`M_joint / SP <= 0.90`) or single-cut KV median `measured/priced` outside `[0.5, 2.0]` or Spearman `< 0.95`. **U is unknown** (no single-cut FP32 KV KL exists on file; Qwen's 66.4% KV KL share in `r4095` makes this the cheapest measurement of U, ~2–3 GPU-h).
- **Kill number & branches:**
  - If on both models KV rank `>= 0.95`, median `measured/priced ∈ [0.5, 2.0]`, and `M_joint / SP > 0.92` (with `KV × 4` and `× 0.25` worse on H1R): **the additive joint price is at its ceiling**. Stop score iteration, finish equal-measured-peak engine reuse (owed 2, 12, 13, 30), and run multi-seed answer verdicts only where step 335 confirms real room above redraw noise.
  - If `M_joint / SP <= 0.90` or KV level/rank fails: derive the stored-path/softmax-replay KV price (and 2-bit state damping if `M_state` wins) to close the gap to `M_joint` across Qwen, Nemotron, and H1R.

**Owed items:** **Owed 28** (measured single-unit KL rival for state+KV) is executed by this test. **Owed 32** (step 335, already running) must finish before any H1R answer run. **Owed 22** (read QBitDelta & FisherQuant whole) is zero-GPU and required before novelty claims. **Owed 2, 12, 13, 30** wait until after this KL gate, before equal-memory answer claims. **Owed 1, 5, 8, 19, 25, 26** have lost their reason (`(bits, slots)` and Qwen counters head order are retired; Nemotron KOR is 568 tokens).

---

### 4. What NOT to Do Now & Earlier Decisions That Were Wrong
- **Do NOT run multi-seed H1R answer sweeps (SP vs G2 vs P4) now:** Step 335 hasn't established room above redraw noise, pre-cut batch drift invalidates pairing, and measured peak memory is not equal yet.
- **Do NOT tune another state-head price variant:** SP already matches split-half measurement reliability (`0.995–0.996` vs `0.991–0.992`).
- **Wrong earlier decision:** Running 1-seed H1R answers at temperature 0.6 with unaligned batches (`decided.md` 12-31 07:13/10:00) before validating KV prices on H1R and before checking uncompressed redraw variance; and spending rounds `i20`–`i23` solely on state-head prices while leaving the 66%-KL KV price unverified cut-by-cut.

---

### 5. Prior Work, Strongest Baseline, and User Question
- **Nearest published work (opened on file / live web):**
  - **QBitDelta** (`rs-12098009`): query- and retention-aware per-head GDN bit allocation for *checkpoint* restores; lacks live write-back recursion (fold-once-in-9), dynamic lowering, KV co-allocation, and Mamba-2 generality.
  - **GGA+PW** (`2610.39931`): static squared-adjoint state DP; misses stored-path recursion error (loses 29% KL to SP on H1R) and KV co-allocation.
  - **LoopKV** (`2611.04137`) & **Kotlar** (`kv-cache-kl-budget`): isolated single-unit KL knapsack for KV only; static, no recurrent state, and O(units) profiling cost (our `M_joint` ceiling).
  - **PM-KVQ** (`2505.18610`), **Downshift** (`2612.18060`): progressive KV lowering only; **2611.38968**: static uniform `(b_kv, b_s)` grid.
- **Strongest existing method on file:** **PM-KVQ (4→3→2) on a fixed GGA+PW state (4–5 bit)** (`P4`/`P5`), already in our comparisons. It does not come first in H1R answers right now only because step 335's noise check and equal-measured-peak engine enforcement are unfinished.
- **Question for the user:** If our joint stored-path price matches the measured single-cut KL ceiling on both state and KV across hybrids, should we freeze the score and focus on equal-peak serving and multi-architecture answer verdicts, or test a tighter memory cap where head-level differences show in answers?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): tests and validates the joint dynamic state+KV price (`M_joint` vs `SP`) in real gradual queues under the fixed `.50` cap.
- 2026-12-28 ("아니 문제설정이랑 실험 결과랑 상관없이 아직 우리만의 기여가 없음 내말은 방법같은거에" / "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): avoids burning GPU-h on reach-dominated SP-vs-P4 answer sweeps before validating whether our joint score has real room on the dominant KV half.
- 2026-12-29 ("기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지"): uses the exact single-cut FP32 KL ceiling (`M_joint`) to decide whether the KV/exchange price can be improved or is already optimal.
- 2026-12-29 ("토큰 단위는 지금 규려할게 아니라니까"): keeps units strictly at state head and KV `(layer, head, K/V)` with no token-position work.
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법..."): targets Contribution 1 directly by closing the unvalidated KV half of the joint score.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): runs the KV single-cut and `M_joint` test on both Qwen3.5-4B (GatedDeltaNet) and Falcon-H1R-7B (Mamba-2).
