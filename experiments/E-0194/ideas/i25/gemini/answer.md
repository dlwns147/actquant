### 1. User Goal, Exclusions, and What the Results Leave Unexplained
The user wants one principled, general method for hybrid LLMs (beyond Qwen3.5) that dynamically shrinks recurrent state and KV cache under a fixed runtime memory cap as generation grows, targeting three contributions: (1) an effective, efficient score and search, (2) a state quantizer for falling widths, and (3) other points distinct to this setting. Fixed constraints: state ceiling 8-bit + 8-slot FP8 write queue (PW), never FP16; KV 4→3→2 bit starting at 4; units are single state heads and single KV-head K/V (no grouping, no token-position/eviction work now); stop when full at lowest widths; no added forgetting; no winning merely because rivals mismanage memory.

The results establish that our stored-path state score and KV score are already near the single-cut FP32 KL oracle on Falcon-H1R-7B (state rank 0.995–0.996 vs noise ceiling 0.991; KV rank 0.994–0.997, rebuilt queue order 0.993; `r4356`, `r4383`), and state/KV cuts are additive within 3% across Qwen, Nemotron, and Tiny-R (`r4095`, `r4179`, `r4197`). Yet on Qwen3.5-4B counters at .50 (`r4392`), all cuts of our queue G combined cost only **+0.48 [-0.74, 1.66]** right lines, while "starting codes" (`uncompressed - nothing cut`) cost **+2.74 [0.10, 5.53]** and full-memory reach costs **~2.0** (of `+5.90` total).

**What `facts.md` leaves out:** First, `uncompressed` (61.8%) ran in **vLLM** (BF16, one sample), whereas `nothing cut` (59.0%, 8-bit fill state + 4-bit KV) ran in **our engine**; on 100 other counter texts (`r3926`) that gap was only `+1.0` pp, and in `r4381` our engine already trailed by 3.8 pp in the first quarter before any cut occurred. Second, cuts *do* raise fresh errors per 100 lines (`+1.17 [0.53, 2.06]`), mostly from KV (`+0.69`), but early errors propagate down each counter and mask later cut errors. Third, on Qwen 8K .50 (`r4095`), the uncut 8-bit state alone carries **26.4%** of G's KL vs only **9.6%** for all state cuts (KV cuts 66.3%), whereas on Mamba-2 hybrids state cuts carry 48–73% of KL (`r4150`, `r4174`, `r4197`).

### 2. Competing Causes of the +2.74 Starting-Code Gap
Three explanations compete for `uncompressed (61.8%) - nothing cut (59.0%) = +2.74 pp`:
- **H1 (Engine/sampling confound):** vLLM and our engine differ in numerics and sampling stream; in our own engine, uncompressed BF16/FP32 scores ~59–60%, so starting codes cost < 1.0 pp.
- **H2a (KV 4-bit starting code):** KIVI g128 + Hadamard on the 6,655-token prompt + early output causes ≥ 60% of the gap while cap memory sits unused until ~1,700 new tokens.
- **H2b (State 8-bit starting code):** The 8-bit affine+PW fill state causes ≥ 60% of the gap (consistent with its 26.4% KL share in `r4095`).

**Best supported:** H1 and H2b are equally plausible today; H1 is strongly suggested by step 305b's `+1.0` gap and H1R's large single-sample variance (`r4377`). We must separate them before building any new quantizer.

### 3. Where Each Lever Can Still Win, and the ONE Test to Run First
**What the numbers say (with $M = 2.0$ pp):**
- **Score / search over the current 8→2 / 4→2 menu:** Closed on Qwen counters. From `r4392`, the ceiling for any better cut order or state/KV split is $U = +1.66$ pp (95% upper bound of `nothing cut - G = +0.48 [-0.74, 1.66]`), so $U < M$. Our stored-path + KV price is already at the single-cut oracle.
- **Starting codes:** $U$ is **unknown** (confounded across engines). If real ($U \ge 2.7$ pp), it is the largest within-reach lever.
- **State quantizer (floor bytes / reach):** Still open. Full memory costs ~2.09 pp on Qwen counters (`5.90 - 3.81`, `r4392`/`r4381`, with all 768 2-bit state heads = 5.75 MB = 1,248 tokens of 2-bit KV vs 1,452-token reach gap) and 8–11 pp on 4K/8K maths/puzzles (`facts.md`). Releasing the 2,112 B/head PW queue at the floor already gained `+3.8 [2.0, 5.8]` pp on 4K .50 maths/puzzles and `+0.45` pp on counters (`r4072`, `r4075`).

**The ONE test to run first (~1.05 GPU-h total):** On the exact 100 Qwen counter texts of step 336, inside **our own engine** (identical sampler, seeds, batching), run three arms (no cap) alongside existing `nothing cut` (59.0%) and `G` (58.6%):
1. `E0`: BF16 KV + FP32 state throughout.
2. `E_KV4`: 4-bit KIVI KV + FP32 state.
3. `E_S8`: BF16 KV + 8-bit fill state.

Measure paired right-line % over step 336's common window. **Kill criterion:** `E0 - nothing_cut` upper 95% bound < 2.0 pp (kills starting codes as a lever).
- **If H1 wins (`E0 - nothing_cut` < 2.0 pp):** Within-reach content on Qwen counters is at ceiling. Pivot to **Contribution 2 (floor-byte state quantizer)** — compacting the 2-bit + PW floor below 7,488 B/head (e.g., freeing the 2,112 B queue + lower-overhead scales/sub-2-bit state) — and wait for step 338 on H1R to judge whether cuts carry real room on Mamba-2 hybrids.
- **If H2a wins (`E0 - E_KV4` ≥ 60% of gap, ≥ 2.0 pp):** Ask the user to allow starting KV above 4 bit while memory is unused, or fix 4-bit KV group size/sinks.
- **If H2b wins (`E0 - E_S8` ≥ 60% of gap, ≥ 2.0 pp):** Redesign the 8-bit state codec (per-channel/group scales or precision-adaptive start) for Contribution 2.

### 4. What NOT to Do Now, Wrong Earlier Decisions, and Owed Items
- **Do NOT** invent another score or search loop over the current 8→2 / 4→2 menu, nor run more uncoupled H1R puzzle seeds (needs 22 seeds/side for 3 pp; batch float drift splits texts at token 1,221 before cuts differ at 5,894).
- **Wrong earlier decision (`decided.md` 12-31 13:18):** Treating vLLM's `uncompressed` row as a matched baseline for our engine's `nothing cut`, and planning a floor-byte state quantizer before resolving whether the larger `+2.74` gap is real.
- **Owed items (`owed.md`):** None must precede this 1-GPU-h test. Items 5, 8 (for content), 19, 25 (on Qwen), and 26 have lost their reason; 28 is running (step 333) or done (step 337); 1, 2, 12, 13, 22, and 30/33 stay owed before final claims or any future H1R answer test.

### 5. Literature Check and Question for the User
Nearest published work (`near.md` & web): **Joint KV+State Quantization (arXiv:2611.38968)** selects static uniform `(b_kv, b_s)` by grid search (no dynamic lowering, no per-head allocation, 16-bit error feedback exceeds FP16 bytes); **GGA+PW (arXiv:2610.39931)** and **QBitDelta (rs-12098009)** allocate static state head widths only; **PACE (arXiv:2610.29545)** and **ReplaySSM (arXiv:2610.13778)** buffer periodic state writes with no dynamic KV co-allocation; **PM-KVQ (arXiv:2505.18610)** and **Downshift (arXiv:2612.18060)** lower KV dynamically only. The strongest existing baseline for the user's goal — **PM-KVQ on a GGA+PW state** — is already in our comparison (and beaten by +11–16 pp at .50 on Qwen, though equal-write-rule rivals await the user's answer).

**Question for the user:** If our test confirms that 4-bit KV or 8-bit state starting codes lose ≥ 2 points while memory is still unused, may our dynamic method start KV above 4 bit (or state above 8 bit) and lower them as the cap fills, and may rivals also use fold-once-in-9?

Requirements:
- 2026-12-24 02:20 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): keeps the fixed-cap dynamic KV + state goal and evaluates levers by their remaining room under it.
- 2026-12-27 02:4x / 03:23 ("아 그래서 8비트 pw를 상한으로 두고 하라 했잖아", "4에서 하면 되지 않나?"): does not raise starting widths without asking the user first, and tests whether starting codes actually lose ≥ 2 pp before asking.
- 2026-12-28 15:50 / 12-29 17:00 ("우리만의 기여점을 계속 찾아서 테스트 해야함", "더 나은 점수, 방법, 해결책을 찾는게 목표"): stops chasing score/search over cuts where $U < M$ and focuses on where a real gain over our own queue G can exist.
- 2026-12-29 23:41 ("토큰 단위는 지금 규려할게 아니라니까"): excludes token-position and eviction levers.
- 2026-12-30 20:29 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. ..."): maps remaining room directly to Contribution 1 (already near single-cut oracle) vs Contribution 2 (starting code / floor-byte state quantizer).
- 2026-12-31 02:27 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해"): retains H1R step 338 and coupled forks (owed 33) for cross-architecture generality.
