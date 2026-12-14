## K1
- **title:** Under shared-pool serving, does compressing the active recurrent state beat StateTier's exact fp32 running state, or a plain fp16 running state, in accuracy-matched goodput?
- **root_question:** A hybrid model serves long-output reasoning from one GPU memory pool, with on-demand allocation (StateTier §4.1–4.2) for every recipe. Does a head-mixed compressed running state (K3 + S20) complete more requests per GPU-second at non-inferior accuracy than (a) StateTier's exact fp32 running state or (b) the cheaper fp16 running state? The answer decides whether hybrid serving engines should compress live state rather than only resting checkpoints.
- **contribution:** If it wins: on Qwen3.5-4B long-output MATH, a head-mixed running-state codec completes ≥1.15× more requests per GPU-second than StateTier's exact-running-state design and ≥1.05× more than a plain fp16 running state, with accuracy within 2 points in every output-length bin. StateTier-, vLLM- and SGLang-style engines would then add a per-head running-state codec under memory pressure. If it loses to R32: the field keeps StateTier's rule "run exact, compress only resting state", and the D1 joint method is justified only by hard single-request caps. If it loses to R16: fp16 running state ships as the cheap default, and the codec is not worth its kernel.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - (1) arXiv:2612.07603 StateTier v2.
    - §4.1–4.2: running states and KV share one buffer, allocated on demand; a request is admitted when its running state plus prefill KV fit.
    - Fig. 2b: on Qwen3.5-9B MATH-500 at 16K, a bf16 running state costs −11.1 points, fp16 costs −2.1, and STEPQuant/DAMP low-bit codecs cost −6 to −7. A fp32 running state with int8 resting checkpoints stays within noise.
    - Removing it removes both the strongest comparator and the fp16 recipe's prior.
  - (2) E-0121 p1d (observations line 118): K3-S20 @96 MB 78.1 vs K3-fp32 @96 MB 71.4, and K3-fp32 @160 MB 80.8 vs K3-S20 @160 MB 79.7.
    - The 160 MB pair, where K3 fits 16K, is the only measured near-uncapped accuracy contrast of the head-mixed codec. Removing it removes the premise that S20 is non-inferior without a cap.
    - It is a dev set, used for planning only.
  - (3) E-0118 p3 (line 9): ALL16 (fp16 state + PW queue, 26.79 MB) is −5.8 vs S20 at 128 MB under a per-sequence cap. That contrast is confounded by S20's 6.8 MB of extra KV, so the fp16 recipe has not been measured uncapped. Removing it removes the reason to expect J to beat R16 on accuracy rather than bytes.
  - (4) E-0125 / E-0126 (lines 110–111): measured state-path and engine tok/s show that the codec's kernel cost is of the same order as its byte saving. Removing them makes the contest trivial on a roofline.
  - (5) E-0096 p4 / E-0100 (lines 22, 29): state codecs fail through longer, capped outputs. Removing them removes the reason to score completed requests rather than tokens.
  - Line 4 (95% fill of per-sequence reservations) no longer supports the contest, because the shared pool replaces reservations. It is dropped from the sources.
- **first_pass:** lead L1 (serving regime), stage-2 K1. Repaired after the pre-gate attack (missing StateTier shared-pool comparator).
- **thesis:** Same field decision as K1: should a hybrid serving engine compress the active running state, or keep it exact? The comparator is strengthened, and a cheaper recipe has been added.
- **hypothesis:**
  - Under on-demand allocation, a running request costs its state plus its live KV. Live KV averages about half the final length: a 13K-token output averages about 6.5K live tokens × 6,656 B ≈ 43 MB.
  - The state is the same fixed cost for every running request, so its share is larger in a shared pool than under peak reservation.
  - Mean bytes per running request: R32 = 51.5 + 43 ≈ 94.5 MB; R16 (fp16 state, 26.3 MB) ≈ 69.5 MB; J (S20, 21.2 MB) ≈ 64.2 MB. Concurrency ratios: J/R32 ≈ 1.47, J/R16 ≈ 1.08.
  - Per-step traffic per request (state read+write plus KV read): R32 ≈ 144 MB, R16 ≈ 93 MB, J ≈ 83 MB.
  - **Prediction:** measured goodput (completed requests per GPU-second at saturation) J/R32 ≥ 1.15 and J/R16 ≥ 1.05, with J's accuracy within 2 points of R32. Against R16, J's advantage is mainly accuracy (head-mixed vs uniform fp16 on slow heads), not bytes.
  - The hypothesis fails if the S20 update kernel's overhead exceeds the traffic saved, or if fp16 is already non-inferior.
- **rival:**
  - **StateTier (R32):** exact fp32 running state with shared-pool on-demand admission. The codec either costs accuracy (its Fig. 2b: −6 to −7 for low-bit codecs) or costs decode time that cancels the concurrency gain, so J/R32 < 1.15.
  - **Cheaper rival (R16):** fp16 running state, no codec, 2× smaller state. StateTier measured only −2.1 on 9B. If R16 is non-inferior, it captures most of J's byte saving at zero kernel cost.
  - **Outcomes WIN excludes:**
    - J/R32 = 1.13 after the shared pool raises R32's throughput (the attack's case): practical tie, so R32 is chosen.
    - J/R16 = 1.02 with R16 non-inferior: R16 ships.
- **estimand:** Ratio of completed requests per GPU-second, J vs each rival. Conditions:
  - one RTX PRO 6000;
  - the same StateTier-style shared pool and admission rule;
  - the same preemption mode (state + KV swapped to host, codec state preserved bit-exactly);
  - the same closed-loop saturating request stream;
  - max_num_seqs above every recipe's pool limit;
  - measured peak ≤ pool.
  - Each recipe must be accuracy non-inferior to R32.
- **poc:**
  - **Units:** 400 held-out MATH items (new200 + E-0097 pool, excluding the E-0121 dev 120) × 3 seeds = 1,200 paired rows. Cap 16,384, finalize87 scorer, reported per bin (<4K / 4–8K / 8–16K / cap).
  - **Accuracy arms:** vLLM fake quant, codec-exact, uncapped KV (no per-sequence cap exists in a shared pool): R32 = K3 + fp32, R16 = K3 + fp16 (no PW queue), J = K3 + S20 on the fast state path the engine uses (E-0125 changed accuracy by −1.9, so the path must match). Paired SE ≈ 1.2 points (scaled from E-0121's 2.2 at 360 rows).
  - **Slice 1, CPU, about 0 GPU-h, a modelled screen:**
    - Replay each recipe's own per-request length traces through a discrete-event StateTier-admission scheduler.
    - Step time comes from a model fit to packed-engine microbenchmarks at 4 fixed batch sizes × 3 mean lengths per recipe (about 1 GPU-h).
    - A modelled J/R32 < 1.0 or J/R16 < 0.95 → KILL early. A modelled WIN only licenses slice 2.
  - **Slice 2, about 2 GPU-h plus build:** the packed engine with the shared-pool admission (implemented once, identical for all recipes), 3 repeats per recipe.
  - **Feasibility fact:** the engine98 lineage currently admits by per-sequence ledger reservation (E-0127). Cheapest check: a one-item oracle smoke of S20 and fp16 state on the packed engine, plus code inspection of the admission path. If the shared-pool admission cannot be built, the verdict stays at slice 1, labelled as modelled: PARK, not WIN.
  - **GPU-hours:** 3 accuracy arms × about 5.6 GPU-h ≈ 17 GPU-h, plus about 3 GPU-h of engine runs, about 20 GPU-h in total. Wall clock about 3.5 h on 6 gs15 GPUs.
- **win_kill:**
  - **Non-inferiority:** a recipe is non-inferior if its paired difference vs R32 has a lower 95% bound ≥ −2.0 points overall AND ≥ −4.0 points in the 8–16K bin. The −2 margin is StateTier's fp16 cost and about the fp32 run-to-run spread it reports.
  - **WIN for J** (ship a head-mixed running-state codec for serving): J non-inferior, J/R32 ≥ 1.15, and J/R16 ≥ 1.05 or R16 not non-inferior. The 1.15 threshold is about 3× the engine's 5–8% repeat spread; 1.05 must exceed the repeat spread on the J vs R16 pair.
  - **R16 ships** (fp16 running state, no codec): R16 non-inferior and J/R16 < 1.05.
  - **KILL for J** (StateTier's rule stands): J not non-inferior, or J/R32 ≤ 1.00. The D1 joint method is then restricted to single-request caps.
  - **Practical tie:** 1.00 < J/R32 < 1.15 → R32 is chosen (exact, simpler).
  - **Inconclusive:** an accuracy interval crossing −2 is reported as inconclusive, with no ship.
  - **Charged overhead:** J pays its fp32-head table, PW queue and codec scratch inside the pool. All recipes pay the same swap traffic. StateTier's int8 resting checkpoints are available to all recipes but give no gain here (no prefix reuse).
- **secondary:**
  - Concurrency achieved per recipe.
  - Per-step traffic split from the engine profile, against the roofline.
  - Per-kernel ms of the state update.
  - Generated tok/s, which can rise through cap-hit inflation (E-0096) and is therefore not the WIN endpoint.
  - Cap-hit and loop rates (E-0104 categories).
  - Whether J's edge over R16 sits in slow heads (a > 0.999, E-0128 p3d), as Lost in Rounding's bias account predicts.
  - Fixed-reservation ratios, for comparison with the original K1.
- **arithmetic:**
  - **Bytes:** fp32 state 50.33 + conv 1.18 MB; fp16 25.17 + 1.18 MB; S20 20 + 1.18 MB; K3 g128 KV 6,656 B/token.
  - **Mean live KV:** about 43 MB at a 13K final length. This assumes linear growth and is an arithmetic planning value; slice 1 replaces it with measured traces.
  - **Concurrency on an assumed 85 GB pool:** R32 ≈ 900, R16 ≈ 1,220, J ≈ 1,320.
  - **Roofline traffic ratios (arithmetic, not measured):** J/R32 ≈ 1.73, J/R16 ≈ 1.12. The measured engine (4–5K tok/s) is far below this roofline, so kernels decide.
  - **Borrowed effects:**
    - StateTier fp16 −2.1 and low-bit −6 to −7 come from Qwen3.5-9B MATH-500 zero-shot at 16K, a different model size.
    - The S20 vs fp32 contrast of −1.1 @160 MB comes from E-0121 p1d (120 dev × 3 seeds, old s32 path, unreviewed).
  - **Precision:** a half-width of about 2.4 points at 1,200 rows. Resolving the −2 margin therefore needs a point estimate of about ≥ +0.4; an inconclusive outcome is likely, and it is declared rather than hidden.

```repair
repair:
- {id: "K1", answers: ["missing StateTier shared-pool admission comparator (fixed per-request reservation overstates J) -> every recipe runs under the same StateTier §4.1-4.2 on-demand pool, admission rule, preemption-by-swap and closed-loop stream; per-sequence caps removed from the contest", "attack's hypothetical 1.18 -> 1.13 ratio -> evaluated inside the contest: below 1.15 is a practical tie and selects R32, so the attack's outcome now picks the incumbent, as it should", "95% fill observation (line 4) no longer valid under a shared pool -> dropped from source; concurrency comes from measured live bytes", "measured GPU peak and page-movement cost -> measured peak <= pool and swap traffic charged to every recipe; codec scratch charged to J"], changed: "Comparator: StateTier shared-pool admission (was fixed reservation). New cheaper eligible recipe R16 (fp16 running state, StateTier Fig. 2b -2.1 pt). Endpoint: completed requests per GPU-second (was tok/s), which closes a length-inflation counterexample. Non-inferiority tightened to -2 pt with 1,200 rows. CPU discrete-event replay as the first slice and early KILL screen. Same field decision; not a new question.", dropped: ""}
```

```searches
searches:
- {query: "StateTier arXiv 2612.07603v2 §4.1-4.2 admission, Appendix B, Fig. 2b", where: "arXiv HTML", hits: ["arXiv:2612.07603 Run Exact, Rest Compressed"], open: "No head-mixed running-state codec tested; no per-request goodput at matched accuracy against a compressed running state; preemption by recompute/swap not described; mean output lengths of the throughput workloads not reported"}
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v2", checked: "2026-12-15"}
papers:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving (v2 details)", date: "2026-12", result: "On-demand shared buffer (running states low end, KV high end, int8 checkpoints between); admit when running state + prefill KV fit. Qwen3.5-9B MATH-500 16K: running-state bf16 -11.1, fp16 -2.1, STEPQuant/DAMP -6 to -7; StateTier within noise (-0.6..+0.7; GPQA-D -2.2 +- 1.0). Offline agent tok/s: 9B 1,695 vs SGLang 1,231 / vLLM 869; 27B 898 vs 532 / 796 (RTX PRO 6000)", assumption: "Running state must stay fp32; gains come from slot efficiency and prefix reuse", endpoint: "MATH-500/GPQA accuracy; offline/online output tok/s on Qwen3.5-0.8B/9B/27B, Nemotron-9B", open: "Head-mixed running-state codecs; goodput without prefix reuse; Qwen3.5-4B; preemption policy", contradicts: ""}
```

**Unverified:**
- StateTier's preemption behaviour beyond the Appendix B fallbacks.
- The output lengths of its throughput workloads.
- Whether the packed engine can host a shared-pool admission path.
- The 85 GB pool size and every roofline figure above (arithmetic, not measured).
