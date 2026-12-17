## K2

**Decision and rival.** The decision is unchanged: at a fixed state budget (7 MB), should a hybrid serving stack spend compute to rebuild the GDN state from the stored tokens, or keep spending bytes, to stop long reasoning from wandering to the cap? The incumbent is more state bytes. The objection adds rivals that cost nothing and that the original WIN rule could not tell apart from a rebuild: resetting the pending-write (PW) queue, re-encoding the state with fresh GGA scales, or any jolt to the state. I keep the decision and recast the test as a contest between recipes (stage 2's rule). The cause becomes a secondary read. This is not a new question.

**Rivals priced before removal.**
- **Published periodic reset (arXiv:2610.15139).**
  - Using its released result: not usable. Its rows are excess NLL at INT4 on a different model, not accuracy on our units.
  - Recreating it: cheap. Zeroing the state at t0 is one more arm with no extra compute, so it stays in the contest as arm QZ.
- **ReplaySSM (arXiv:2610.13778; new).** It keeps a high-precision recurrence checkpoint (FP8/FP16 with stochastic rounding) next to an NVFP4 copy that is only read. On Qwen3.5-4B GPQA it is within +1.5 points of FP32.
  - Using its result: not usable here. Those rows are at ≥ 12 bits/value, which is about 19 MB of state. Our 7 MB is about 4.5 bits/value.
  - Recreating it at 7 MB: ineligible. The second copy alone breaks the budget.
  - It stays a comparator in the follow-up equal-memory contest, in the "more bytes" family. It also independently supports the mechanism: rounding that is fed back into the recurrence grows with length.

---

- **title:** Erase it or reset it? Rebuilding low-bit GDN state from tokens versus cheap state resets at equal bytes in long reasoning (a branch contest with matched queue state)

- **root_question:** At a 7 MB GDN state, on generations still open at 4,096 tokens, does rebuilding the state from the stored tokens (fp32 pass, one rounding, empty queue) beat every zero-compute reset that changes the same codec state? The resets are queue drop with re-encode, a random jolt of the same size, and zeroing. The bar is a paired +5 points in final accuracy. If it does, the rebuild goes on to an equal-peak-memory contest against more state bytes. If a cheap reset wins instead, that reset goes on.

- **contribution:** The answer chooses between three things a hybrid serving stack could ship:
  - periodic rebuild from tokens (compute replaces bytes);
  - a zero-cost periodic reset (queue drop, re-encode, jolt or zeroing, which would make 2610.15139-style resets competitive on hybrids);
  - nothing after 4K, because the damage sits in the trajectory.

  It also fixes the horizon the allocation cost model (lht1) must price:
  - error since the last rebuild, if the rebuild wins;
  - forward rounding, if every state intervention fails while full-precision continuation (FF) wins;
  - entry into wandering (first passage), if FF also fails.

- **source_type:** bridge (our observation × a paper's account)

- **source:** Sources (1)–(6) as in the candidate:
  - p71: wrong answers are 94–96% cap hits; cap rate follows accuracy.
  - p72/p76: the plans separate only after 2K tokens.
  - p74: the carried state drifts 0.14–0.29 from a token-by-token replay.
  - p60: per-token rounding without the queue costs about 3 points; the PW queue is worth about 9 points at 8 bit.
  - 2610.15139: periodic reset.
  - 2601.05693 / 2512.12895 / 2612.11997: the trajectory rival.

  Added:
  - (7) obs line 345: `apply_prefill` empties the PW queue, which is the attacker's mechanism. It also means the queue-drop arm can be built with an existing code path.
  - (8) obs line 304: the PW queue holds the GGA rounding residual. The confound is therefore error feedback, not storage.
  - (9) arXiv:2610.13778 (ReplaySSM): split-precision recurrence. It is the strongest published recipe that targets fed-back state rounding, priced above.

  Caveat: one model, one plan (Qwen3.5-4B W4, K3 KV, DB7).

- **first_pass:** Stage-1 entry 3 → candidate K2 (rebuild branch) → this repair. What changed after the objection:
  - The rebuild is no longer judged against deployed continuation (QQ) alone. It must beat a re-encode control with the same queue state and the same encode operation, plus a random jolt of the same size.

- **thesis:** In low-bit long generation, is the damage in the **content** of the accumulated state error (removable only by recomputing from tokens), or in **the codec's dynamic state** (queue backlog and stale scales, which a free reset removes)? Or is it in neither? Whichever recipe wins at matched cost moves to the bytes-versus-compute contest.

- **hypothesis:** Two mechanisms follow from the gap.
  - **M1, accumulated content error (kept).** Per-token rounding errors propagate through the GDN transition. After about 2K tokens their sum biases the state away from closing the reasoning. Only a state rebuilt from the tokens removes that sum.
    - Prediction: RQ beats QE, QK and QZ, each by at least +5 points.
  - **M2, codec dynamic state (the attacker's mechanism).** A populated queue and stale scales push future writes across rounding thresholds. A reset at t0 is enough.
    - Prediction: QE ≈ RQ > QQ.
  - **Why M1 is kept as the method.** It is the only mechanism that requires compute and so answers the decision. M2 is weaker as a hypothesis: obs p37 found queue and range growth "not supported" as causes of the plan gap. It does not need to be argued away, though. It enters the contest as the cheapest recipe and ships if it ties.
  - **Third rival, H-kick.** Any jolt of the state at t0 breaks the wandering attractor.
    - Prediction: QK ≈ RQ.

- **rival:** Three rivals:
  - **Cheapest-recipe rival:** QE or QK reaches RQ, covering the queue, the scale refresh and the jolt.
  - **H-traj:** FF ≈ RQ ≈ every reset ≈ QQ.
  - **Incumbent:** more bytes, deferred to the follow-up contest; ReplaySSM is ineligible at 7 MB (priced above).

  Counterexample test, on the same eligible units, with the WIN rule given in win_kill:

  | Case | QQ | QE | QK | QZ | RQ | FF | WIN-rebuild | WIN-cheap | Selected |
  |---|---|---|---|---|---|---|---|---|---|
  | (a) Attacker's queue story | 30 | 42 | 40 | – | 42 | 50 | fails: RQ − QE = 0 | QE: +12, LB ≈ +7 | QE (zero compute). Correct. |
  | (b) H-kick | 30 | 33 | 41 | – | 42 | – | fails: RQ − QK = +1 | QK | QK. Correct. |
  | (c) Scale refresh | – | ≈ RQ | – | – | – | – | fails | QE | QE. QE applies the same encode to the carried state, so refresh is inside the control. |
  | (d) Mixed: reset +6, content +6 | 30 | 36 | 35 | – | 42 | – | RQ − best cheap = +6, LB ≈ +0.5 | – | RQ, rightly: content error adds beyond the matched reset. |
  | (e) Regression to the mean / selection | – | – | – | – | – | – | units are fixed before branching; every arm shares units and seeds | – | – |
  | (f) Rebuild-path compute (fp32 prefill vs bf16 decode) | – | – | – | – | – | – | if it helps, the rebuild still wins as a method; quantization vs compute is a secondary read | – | – |

  No case was found in which a rival is true and WIN-rebuild fires wrongly. In (a) the attacker's own numbers now select QE, which is the right action.

- **estimand:** Paired differences in final accuracy (finalize87; a capped generation scores 0), with continuations clustered by trace. The differences are RQ − QE, RQ − QK, RQ − QZ, X − QQ for every arm X, and FF − QQ. Units are DB7 7 MB continuations from t0 = 4096 that were still open at t0.

- **poc:** Units are P52DB7 dev generations (120 items × seeds 6–9; W4 AWQ, K3 KV, GGA+PW at 7.00 MB) that were open at 4,096 tokens. The count is measured first, on CPU, from the saved gen_ids. Expected about 300 traces.

  All arms branch from the same prefix and keep the deployed KV:

  | Arm | GDN state at t0 | PW queue | Compute | Continuation |
  |---|---|---|---|---|
  | QQ | carried (replayed through the codec, p74 path) | carried | – | codec |
  | QE | carried, dequantized and re-encoded by the same one-time encode as RQ | empty | – | codec |
  | QK | carried + Gaussian jolt; norm per head = ‖S_R − S_C‖_F, fixed seed per trace; then same encode | empty | – | codec |
  | QZ | zeroed | empty | – | codec |
  | RQ | fp32 prefill of the prefix, one rounding to the plan widths | empty | prefill | codec |
  | FF | fp32 rebuild | – | prefill | fp32 state (ceiling) |

  - QZ is the 2610.15139-style single reset.
  - Conv states are not quantized. They are carried in all arms and recomputed only in RQ and FF; the size of that difference is logged.
  - Two continuation seeds per trace, shared across arms. Sampler from Suite v1; total cap 16,384 tokens.
  - Feasibility checks, before any GPU run:
    1. Can the harness read, clear and re-encode the fq125 queue at a given step? `apply_prefill` already empties it.
    2. Can the vLLM prefill run with fp32 state and then switch the codec on for decode? If not, use 16-token boundary rounding and label RQ as weaker.
  - Run a one-trace smoke first, then the full set. Not staged, to avoid racing.

- **win_kill:** The contest, with the cheap set C = {QE, QK, QZ}.
  - **WIN-rebuild.** Selects RQ when, for every c in C:
    - RQ − c ≥ +5 with a 95% lower bound > 0 (intersection-union, so no multiplicity correction), and
    - RQ − QQ has a lower bound > 0.

    Action: run the method contest. Periodic rebuild every R = 4096 tokens, on the DB7 and HG7 plans, against the more-bytes incumbent and ReplaySSM-style split precision, at equal measured peak memory (rebuild workspace included). The rebuild compute (about T²/2R prefill tokens) is charged against the 6,000 tok/s target. Fresh items.
  - **WIN-cheap.** Applies when WIN-rebuild fails and some c in C has c − QQ ≥ +5 with a lower bound > 0. Select the best such c; ties go to the simplest, in the order queue drop, then jolt, then zero. RQ is not selected, because it ties at higher cost. That c goes to the same equal-memory contest as a periodic reset. RQ retires.
  - **KILL-state.** FF − QQ ≥ +5 with a lower bound > 0, but RQ − QQ has an upper bound below 0.4 × (FF − QQ), and every c − QQ has an upper bound below +5.
    - Rebuild and all resets retire for this hybrid at 7 MB.
    - lht1 prices forward rounding; the more-bytes incumbent stands.
  - **KILL-traj.** FF − QQ has an upper bound below +5. No state intervention after 4K helps, so the cost model weights entry into wandering (first passage).
  - **Third recipe across both plans.** A recipe ships only if it wins the follow-up contest on both DB7 and HG7. A recipe that wins on one plan only is reported per plan and does not ship.
  - **Inconclusive.** Any deciding interval that crosses its margin. Nothing ships, no recipe retires, and the intervals are reported.

- **secondary:** Cause reads, none of which decide the contest:
  - Share recovered, (RQ − QQ)/(FF − QQ). The ≥ 40% test from the original estimand moves here.
  - Content effect at matched queue and encode (RQ − QE) against jolt effect (QK − QE).
  - Cap rate and 16-gram repeat rate after t0, per arm.
  - Per-layer relative drift at t0 against recovery per trace: does drift predict who recovers, or is it the "chaos" p74 assumed?
  - The same contest at t0 = 2048 and 8192, one seed, as a depth read. H-traj predicts recovery shrinks with depth.
  - Conv-state recompute difference.

- **arithmetic:**
  - **Tokens.** About 600 continuations × 6 arms × about 8K mean (assumed; at most 12.3K each) ≈ 29M tokens. At the p59 rate (about 3M tok/GPU-h, vLLM fake-quant) that is about 9.6 GPU-h. Rebuild prefills are 2 × 300 × 4K ≈ 2.4M prefill tokens, which is minutes. About 2.5 h wall on 4 gs15 GPUs; within 64 GPU-h and one cycle.
  - **Precision.** Trace-clustered SE per pairwise difference is about 2.5–2.8 points (assumed paired SD 0.6, about 300 clusters). The +5 margin is therefore about 2 SE.
  - **Memory.** Every arm holds 7.00 MB of state. RQ and FF add only transient fp32 workspace for one layer, about 2 MB per sequence: about 50 MB of fp32 state per sequence across 24 layers. QE, QK and QZ add nothing.
  - **ReplaySSM at 7 MB.** Not feasible: FP8 recurrence plus an NVFP4 read copy is ≥ 12 b/value, about 19 MB, against 7 MB ≈ 4.5 b/value.
  - **Borrowed size.** The FF − QQ span on open traces is assumed to be 20–30 points, from DB7 46.7 against 76–80 for fp32 state on all items (p60/p69). It has not been measured on the open subset; this run measures it.

```repair
repair:
- {id: "K2", answers: ["Fresh PW queue in RQ (empty) vs populated in QQ could produce WIN without accumulated matrix error -> WIN-rebuild now requires RQ to beat QE (carried state re-encoded by the identical one-time encode, queue empty) by >= +5 with LB > 0, so queue state and scale refresh are matched; under the attacker's numbers (QE ~ RQ = 42) WIN-rebuild fails and WIN-cheap selects QE", "Attacker's proposed queue-only arm -> subsumed by QE (same queue change plus the same encode as RQ), also a zero-cost recipe that ships if it ties", "Rival 'any perturbation helps' (exposed by the same logic) -> norm-matched random-direction arm QK, queue empty, in the contest", "Published periodic reset 2610.15139 -> its published rows are not usable here (NLL, other model); recreated as arm QZ at zero compute", "Cause vs method (rival cause satisfies WIN) -> recast as method contest; share >= 40% and drift reads moved to secondary"], changed: "test: 3-arm causal split -> 6-arm contest (QQ, QE, QK, QZ, RQ, FF) with matched queue/encode controls; WIN = RQ beats every zero-cost reset, else the best reset ships; added ReplaySSM as priced comparator for the follow-up equal-memory contest", dropped: ""}
```

```searches
- "recurrent state perturbation or reset to escape repetition loops in linear attention / Mamba hybrid LLM long reasoning 2026" (standard) -> no runtime state-reset/perturbation-for-loops result on hybrids; 2601.05693, 2512.12895 (already cited), 2602.12078 (loop as state collapse, CUSUM early detection, transformer only), 2601.01972 (Mamba hidden-state poisoning, caution on perturbation)
- "recompute SSM state from tokens quantized state error accumulation re-prefill rebuild hybrid model serving" (standard) -> arXiv:2610.13778 ReplaySSM: high-precision recurrence checkpoint + low-precision read copy, window L=16; Qwen3.5-4B GPQA FP8+SR +1.5 vs FP32, shared NVFP4 -3.2; KL at 128K 0.136 -> 0.0038 with FP32 recurrence (NVIDIA blog https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/; PDF text not extractable, numbers from the blog)
```

Sources:
- [ReplaySSM: Cache SSM Inputs, Not State (arXiv:2610.13778)](https://arxiv.org/pdf/2610.13778)
- [NVIDIA blog: ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- [Circular Reasoning (arXiv:2601.05693)](https://arxiv.org/pdf/2601.05693)
- [Wait, Wait, Wait… Why Do Reasoning Models Loop? (arXiv:2512.12895)](https://arxiv.org/html/2512.12895)
- [arXiv:2602.12078](https://arxiv.org/html/2602.12078v2)
- [Hidden State Poisoning Attacks against Mamba-based LMs (arXiv:2601.01972)](https://arxiv.org/pdf/2601.01972)
