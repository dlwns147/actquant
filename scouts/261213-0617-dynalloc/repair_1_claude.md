## K1

**Original field decision.** Should a hybrid server give the running recurrent state a precision that changes during a generation under a per-sequence memory cap M? Or should it fix the state codec per deployment, with the KV cache as the only online lever (the StateTier default)? The rival that makes this matter is the strongest static or continuous recipe at the same peak bytes. That is progressive KV over an fp32 state, or a static 8-bit stochastic-rounding (SR) state with KV3. Both gate objections reduce to this: the old comparator set could be won while the shipped recipe was one of the omitted rivals. I made no change to the decision, so the repair is not a new question.

- title: Contest an online fp32-to-compressed state switch against the strongest static and progressive recipes; a static 8-bit SR state decides whether the question survives
- root_question: At an equal per-sequence peak M, does an online policy that holds the running state at fp32 until the growing KV cache fills M, then compresses it once and applies progressive KV, beat every faithful static or continuous recipe on long-output accuracy? That means static cells, PM-KVQ over fp32 state, PM-KVQ over a static 8-bit SR state, and static KV3 with an 8-bit SR state. The margin is a paired +0.04 (capped = 0).
- contribution: If the switch wins, state dtype becomes a per-request, time-varying allocation variable in hybrid serving. If a static 8-bit SR state ties it, deployments should ship that cheaper recipe and time-varying state precision is retired at this cap. If progressive KV over fp32 wins, state compression is not worth its damage at that M. All three outcomes change what a serving stack does.
- source_type: bridge (our observation × paper accounts) + lit-open
- source:
  - **E-0108 by length and memory budget (obs 12-13).** It gives the incumbent cells, the 8-16K gap (K3S5 .66 vs KV4+fp32 .85) and the length limit L(M). Without it there is no effect size.
  - **E-0100.** Per MB, running-state compression costs 1-2 points more than KV above 4K. This orders the degradation hierarchy. Without it the schedule has no principled order.
  - **E-0109 and PI note.** GGA+PW at 5 and 6 bits does not close the long-output gap (ZebraLogic −0.11 and −0.12 vs KV3+fp32). This is why the switch target is not assumed to be S5.
  - **Lost in Rounding (2611.12127).** SR at the same width removes the length increase. This is the rival that makes the static 8-bit SR arm D eligible, and without it D has no source.
  - **LoReS (2611.01864).** Per the gate quote of Appendix G Table 20, Qwen3.5 AIME SR INT8 is 79.5 vs RTN 54.0 vs FP32 82.3. I did not read this table myself.
  - **StateTier (2612.07603).** It keeps the running state at fp32 and leaves mid-generation switching open.
  - **PM-KVQ.** Verified from its README: progressive per-block lowering, sensitivity profiling, `allocate_memory.py` budget in MB, `--fbit_choices 4,2`, sink, window and initial tokens at 16 bits. Without it the B arms would be unfaithful.
  - **Dropped as decoration:** LeapQuant and ReplaySSM. I read ReplaySSM's abstract only. It states no FP8+SR or reasoning-vs-FP32 numbers there, so I do not rely on it.
- first_pass: Stage-1 entry 1. The repair adds three things. (1) The comparator set is fixed. (2) The byte accounting is corrected. (3) A cheap decisive first stage runs before the switch is built.
- thesis: D1 (joint KV + state allocation by length), narrowed to whether state precision should vary over time.
- hypothesis:
  - **Kept mechanism (degradation by marginal cost per MiB freed).**
    - Spend the cheapest loss first, KV4→KV3 (E-0079: about 1/8 of the KV2 cost).
    - Spend the state next, once and late. State damage grows with the decode steps run under the compressed state (the accumulating-bias account) and is costlier per MB than KV (E-0100).
    - Spend KV2 last, because it collapses (E-0108).
    - Prediction at M=75 and 100 MiB: on items longer than the switch step, S beats the best static or progressive recipe by at least half of the 0.19 gap, scaled by the share of reachable items.
  - **Weaker mechanism, not run.** Protect the KV written while the state was fp32, because a compressed state taints the KV rows written under it (E-0069/E-0070). E-0082 shows the KV-carried tail is about 0 at GGA's own widths, so it gives no separate prediction.
- rival: The strongest rival is D, static KV3 + 8-bit SR state (12 MiB plus scales). Under bias-driven failure (2611.12127) it can be near fp32 on 8-16K items while keeping about 13.9K tokens of capacity at M=100. Concrete outcome under the rival: S = .76, D = .76, A = .71, B-arms .72-.74. Then S minus D has lower bound below 0, and the WIN clause "S − max over all recipes has lower 95% bound > 0" fails. This outcome selects D. The other rival is B1, progressive KV over continuous fp32. It wins when capacity is not binding (M=126) or when the switch shock exceeds the capacity gain. Outcome: B1 = .78 > S = .74 selects B1.
- estimand: Paired accuracy difference (capped, or over L(M) = 0) between S and the strongest other recipe, pooled over M ∈ {75, 100} MiB and MATH + ZebraLogic. M=126 is a control. The recipe set is A, B1, B2, B3 and D below.
- poc:
  - **Codec bytes (corrected).** Per token KV, assuming 8 attention layers × 4 KV heads × 256 head dim (the head dimension is unverified):
    - 16,384 values per token
    - g128 scales add 0.25 b per value (512 B), giving K4 = 8.5 KiB, K3 = 6.5 KiB and K2 = 4.5 KiB
    - 6.5 KiB matches Codex's figure; my earlier 8.55 was wrong
  - **State bytes.** fp32 is 48 MiB, S5 about 8.7 MiB and SR8 about 12 MiB plus scales. The conversion transient is one layer's fp32 state (about 2 MiB of 24 GDN layers) when converting layer by layer. It is counted in the peak.
  - **Capacity.**
    - M=75: fp32+KV3 reaches about 4.2K tokens; S5+KV3 reaches about 10.4K.
    - M=100: fp32+KV3 reaches about 8.2K; S5+KV3 reaches about 14.4K; SR8+KV3 reaches about 13.9K.
    - M=126: fp32+KV3 reaches about 12.3K; at M=126 S5 or SR8 with KV3 reach about 16K.
    - Recompute these in the harness with the real codec bytes.
  - **Stage 1 (decisive, about 1 GPU-h, plus CPU).**
    - (a) From stored E-0108 rows, count reachable failures per M. A reachable failure is an item longer than the switch step that the best static recipe fails (capped or wrong) and KV3+fp32 uncapped solves. Proceed only if at least 48 are reachable (twice the 24 needed for +4 pp at n=600). Fewer than 24 retires the question. Also report the exact paired discordance so the GPU cost is priced on real q.
    - (b) Run arm D once, uncapped to 16K. Static arms are prefix-exact under seeded sampling, so one run is rescored per M. Compare D to KV3+fp32 on items with A0 length above 8K.
  - **Stage 2 (if stage 1 passes).** Run B1, B2 and B3 per M, since the schedule depends on M. Run S per M as a continuation from the fp32 prefix. Roughly 8 generation runs at 0.5-1 GPU-h each, 4-8 GPU-h in total at 3,500 tok/s. This is far below the 64 GPU-h cap.
  - **Arms (all W4 awqclipstd, Qwen3.5-4B, vLLM fake quant at exact codec values, same items and seeds):**
    - A: the best static cell per task and M, oracle-chosen over KV{4,3,2} × {fp32, S5, SR8}.
    - B1: PM-KVQ over continuous fp32 state. It uses the released allocator, with `fbit_choices` 4,3,2 and sink, window and initial tokens at 16 bits as a stated deviation.
    - B2: PM-KVQ over static SR8.
    - B3: PM-KVQ over static S5.
    - D: static KV3 + SR8.
    - S: fp32 until KV + state hits M, then one switch to the stage-1-chosen target, then PM-KVQ-style KV step-down.
  - **Units:** MATH 600 (short200 + e90 + new200) and the E-0108 ZebraLogic set (size unverified), 16K cap, seeded per item.
  - **Feasibility facts to check on one item:**
    - (1) The fake-quant path implements SR8 with a counter-hash seed, which is bit-reproducible.
    - (2) The path can switch the state codec at a given step. Compare it with an offline replay switching at 2K.
    - If (2) fails, run all arms on one engine (D-065).
- win_kill:
  - **WIN.** S minus max(A, B1, B2, B3, D) has a paired 95% lower bound above 0 and a point estimate of at least +0.04. Basis: half the 8-16K gap times the reachable share, about 0.3, gives +0.03 to +0.06. No M × task cell may be below −0.03.
  - **Stage-1 gate.** If D − KV3+fp32 on items above 8K is within ±0.02 or better, the switch question is retired. D is shipped, and a new question follows: is D beaten by anything? If fewer than 24 failures are reachable, retire the question.
  - **Outcomes (apply to every eligible recipe):**
    - **S wins.** D1 adopts the switch. D3 builds in-place layer-wise recompression and the contest moves to measured runtime memory.
    - **D wins or ties S** (S − D within ±0.02). Ship static SR8. Time-varying state precision is retired at M ≤ 100 MiB. The loss is restricted to the tested whole-state policy, so partial-state schedules are not retired.
    - **B1 wins.** Compression is not worth its damage at that M, and progressive KV over fp32 is the recipe.
    - **A wins.** Static choice suffices, which means a length predictor would be needed to pick the cell.
    - **Interval crosses +0.04 with a lower bound above 0.** Report it as a win below margin. Ship nothing, and mark the cheaper qualified recipe (the best static or D) as sufficient.
- arithmetic: As above, with all bytes charged: codes, g128 scales, bf16 window (equal across arms), PW queue and the 2 MiB conversion transient. Projected paired precision is about ±0.02-0.035, from about 150-200 eligible items per M with discordance 0.1-0.3. The unverified inputs are the head configuration and the ZebraLogic n. Stage 1 prices the real discordance before the GPU spend. Borrowed effects: E-0108's bin gaps (same model, fake quant, one seed) and the cited AIME numbers from LoReS (a 9B-class model, a different cap, from the gate's quote).

```repair
repair:
- {id: "K1", answers: ["strawman rival: B omits PM-KVQ operations and static SR (Codex) -> poc arms B1/B2/B3 faithful via the released allocator, plus D static KV3+SR8", "static KV2+fp32 cannot stand in for progressive KV+fp32 (Codex) -> B1 progressive KV over continuous fp32", "K3 8.55 KiB vs 6.5 KiB codec (Codex) -> corrected bytes K4 8.5 / K3 6.5 / K2 4.5 KiB, conversion transient priced", "WIN can fire while the shipped recipe is static SR8 (Claude gate) -> win_kill requires S minus max over all recipes including D, and the stage-1 gate retires the question if D ties fp32", "reachable-failure ceiling missing (Codex K2) -> stage 1(a) counts reachable failures from stored rows, requires at least 48 of 600, retires below 24", "A cannot lose by structure (Claude gate) -> A kept only as an oracle comparator, B1 and D carry the contest", "loss cannot retire partial-state schedules (Codex) -> retirement restricted to whole-state policy"], changed: "comparator set (B1/B2/B3/D added), corrected byte accounting, stage-1 gate (reachable failures from stored rows plus one static 8-bit SR arm D) before building the switch, all-recipe outcome table; hypothesis recast as degradation order by marginal cost per MiB; cause is a secondary read", dropped: ""}
```

```searches
searches:
- {query: "PM-KVQ GitHub README operations (progressive bit schedule, allocate_memory, fbit_choices, budget unit)", where: "github.com/thu-nics/PM-KVQ", hits: ["arXiv:2505.18610 PM-KVQ"], open: "budget unit is MB; behaviour when exceeded not stated; no hybrid or recurrent support"}
- {query: "ReplaySSM abstract (FP8 checkpoint, SR, reasoning vs FP32)", where: "arxiv.org/abs/2610.13778", hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State"], open: "abstract page states no FP8+SR and no reasoning accuracy vs FP32; the gate's 'within FP32 noise' is unverified by me"}
refs:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/abs/2610.13778", checked: "2026-12-13"}
papers: []
```

**Not verified:**
- LoReS Table 20 (taken from the gate's quote).
- ReplaySSM's accuracy numbers.
- Qwen3.5-4B's head configuration, which I assumed for the byte arithmetic.
- The ZebraLogic item count.
- Whether the fake-quant path can switch the state codec mid-run.
- PM-KVQ's behaviour when the budget is exceeded, which I handle with the L(M) cap convention.
