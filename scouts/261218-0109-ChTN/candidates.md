# Candidates (batch 261218-0109-ChTN; order random; source hidden)

## K1
- title: Preserve off-subspace erasure in a compressed Gated DeltaNet state
- root_question: At the same serving cost, can a compressed key-side state with a short history of off-subspace writes improve 16K reasoning accuracy by at least 3 percentage points over the best existing state codec or a larger static key projection?
- contribution: A frozen Gated DeltaNet can spend state bytes on recent directions used for erasure and readout more effectively than on additional permanent key coordinates or a low-rank value representation. A win would give serving teams a structural alternative to lowering state precision at tight memory budgets.
- source_type: bridge (our observation x a paper's account)
- source: E-0096 p4, observations line 29, establishes a 19-point PACE48 deficit against FP32 state on the fixed engine path, all through unfinished thinking. Removing it leaves no measured target-regime damage anchor. arXiv:2612.21548 abstract reports roughly four effective key dimensions out of 128 across frozen Qwen3.5 checkpoints. Removing it removes the empirical reason to try a small persistent key subspace. arXiv:2612.02307 §§3–4 and Table 1 establish the value-side structural comparator and its short-output evidence. arXiv:2602.04852 abstract establishes static key/query reduction as the simpler control. Removing either structural paper makes the proposed contest too weak.
- first_pass: Stage-1 entry 2. The literature map sharpened Plane's PACE comparison and identified static key reduction as prior art. The redesigned codec retains recent discarded key directions in both the erase prediction and the readout. It must beat a larger static key projection that spends the same bytes.
- thesis: D1 state-side method for frozen Qwen3.5-4B. Hybrid frontier rows 2–4 cover the incumbent GGA+PW, PACE and Plane routes.
- hypothesis: Let U be an orthonormal key basis fitted on non-verdict traces and shared across the two value heads that share keys and queries. Store Z = UᵀS and represent the recent orthogonal state by H = Σ_j a_j k_(j,⊥) d_jᵀ, with a_j equal to the product of scalar decays since write j. For the actual GDN update S' = αS + k dᵀ, compute d = β[v − α(ZᵀUᵀk + Hᵀk_⊥)]. Update Z' = αZ + Uᵀk dᵀ, decay H and append the new orthogonal pair. The read uses Z'ᵀUᵀq + H'ᵀq_⊥. Expiry removes only an orthogonal term. With complete history and exact arithmetic this represents the dense recurrence. At finite history it retains recent contributions through both paths that a static projection discards. The testable assumption is that long-lived useful state fits a small fixed subspace while consequential excursions outside it are recent. The predicted gain is at least 3 points against spending the same bytes on permanent rank or existing codecs.
- rival: The strongest eligible incumbent is the development-selected feasible recipe from GGA+PW, PACE, Plane and static key projection at the same cap. Static projection includes rank-revealing QR without recovery training and the challenger's own basis with the queue bytes spent on permanent rank. Concrete counterexample to the first-pass WIN: the challenger scores 58%, Plane 52% and the larger static projection 59%, all at the same peak and speed with the retrieval guardrail met. A Plane-only comparison would pass its accuracy, cost and retrieval clauses while selecting the wrong recipe. In the repaired contest, the challenger is −1 point against the eligible incumbent and fails the accuracy clause. If it instead beats the entire envelope but misses the throughput or amortized cost clause, the incumbent remains the serving choice.
- estimand: Paired difference in correct completion by the unchanged 16,384-token cap, averaged equally over fresh MATH and ZebraLogic items, between the frozen candidate and the incumbent selected on independent development data under one measured W4/K3 serving cap.
- poc: Start with Qwen3.5-4B W4 and fixed KIVI K3. Reproduce Plane's nearest published 4B row before using it as a deployed comparator. On 96 disjoint development items, compare FP32 state, the strongest eligible incumbent, a static projection and the proposed codec by free-running correct completion. First establish that the best eligible incumbent leaves at least 3 points of plausible recoverable headroom near the 7 MB state target. The PACE48 deficit alone does not establish this. In parallel, check packed peak and throughput on fixed shapes, and verify factor updates against dense recurrence with no eviction. If headroom or an eligible packed implementation is missing, stop before the verdict and record the feasibility result. Otherwise lock both recipes and judge on 512 fresh items, 256 per task, with two paired seeds and item-clustered intervals. The fresh manifest count is a prerequisite and remains unverified. Use the Suite scorer and its 8K–32K RULER-hard guardrail. Budget up to 8 GPU-hours for the first slice and roughly 32–42 GPU-hours for the contest, subject to measured throughput. Run the first slice within one four-hour cycle after GPUs are available.
- win_kill: WIN if the paired lower 95% bound against the locked feasible incumbent exceeds +3 points, the challenger fits the same measured peak at the same batch and context, and packed decode meets 6,000 generated tokens/s per RTX PRO 6000 without reducing incumbent throughput. Require the long-input macro lower bound above −1 point and report every task and length. Include build and selection cost in the deployment comparison. KILL if a valid match places the upper accuracy bound below +3 points or the cheaper recipe wins at equivalent accuracy. This retires the finite off-subspace history as a useful state representation for this checkpoint, cap and workload. An interval crossing +3 points is inconclusive. A broken comparator, a failed codec oracle, or a serving-cost miss before an eligible run is a feasibility result.
- secondary: At equal capacity, remove the recent complement from the erase prediction alone and then from the readout alone, with a same-path no-op control. Measure the resulting error in the native key-conditioned prediction and correct completion. Compare against spending the queue bytes on permanent rank. These reads distinguish recovery of missing erase information from a purely better readout and play no role in WIN.
- arithmetic: Illustrative batch-one layout, before the measured peak check. At r=16, the BF16 shared bases are 384×128×16×2 = 1,572,864 bytes and Z is 768×16×128×2 = 3,145,728 bytes. Four BF16 complement pairs of two 128-vectors per state head cost 768×4×256×2 = 1,572,864 bytes, for 6,291,456 bytes before decay metadata, alignment or scratch. Removing the queue pays for five additional permanent ranks with these storage formats. Choose the actual admissible ranks after arena profiling. Count shared bases once, per-request factors and queues at actual occupancy, and all scratch, scales and KV in every peak. Log each recipe's build and calibration GPU-hours separately. For the intended serving workload, compare total GPU time as setup GPU-hours plus actual decode and prefill GPU-hours. Report the request count at which extra setup amortizes, or report that it does not. At 512 independent items and 20% item-level discordance, planning SE is about 2.0 points and the 95% half-width about 3.9 points. Two seeds are clustered within item. An observed gain near 7 points can clear the +3-point lower-bound requirement at that precision. If development discordance is higher, the trial may be inconclusive. The 19-point borrowed effect is PACE48 versus FP32 state in E-0096 p4 and supplies no expected effect size for this codec.

Pre-gate attack on K1 (quoted):

```attack
Strongest omitted recipe: the incumbent is stated as a family, but the contest does not fix GGA+PW at the 7 MB state target as the head-to-head comparator. On these units the best measured recipe at about 7 MB is the project's own per-head DP plan with the GGA+PW codec (P52DB7, 46.7 on MATH dev) or the group-rescaled plan HG7 (53.5, +6.9 to +8.3 over DB7 on three seed sets). A structural codec is only worth building if it beats HG7. The candidate does not name HG7 as a locked comparator, and it should.

Uncharged cost 1: the exact recurrence. The update d = β[v − α(ZᵀUᵀk + Hᵀk_⊥)] needs the full key k, but the stored state has only rank r plus four recent complement pairs. So the erase prediction is inexact whenever k has energy outside U and the queue. The candidate's claim that expiry removes "only an orthogonal term" is right for the stored state but wrong for the prediction. The erase error then feeds every later write, and the candidate has no check of that on cap-hit traces. Spearman of one-step costs against deployed cost is only 0.59 to 0.90 (p65), so one-step reconstruction error will not predict this.

Uncharged cost 2: decode compute and bandwidth. Per-token work gains a basis projection, a complement-pair append, a decay of H and an orthogonalization. The 6,000 tok/s per GPU bar sits at the edge (engine already host-bound at about 3,175 to 4,452 tok/s in p6). Throughput is a WIN clause, but the candidate has no kernel, so a throughput failure before any accuracy run is likely.

Uncharged cost 3: the basis. U is fitted on non-verdict traces, and 2612.12939 and p76 show calibration length matters (2K vs 16K). A basis fitted on short text may miss directions that matter after 2K tokens. That fit cost and its length sensitivity are not charged in the matched-cost arithmetic.

Outcome selecting the cheaper recipe: HG7 scores 53 and the candidate scores 55, but the candidate misses 6,000 tok/s or carries more peak than 7 MB once scratch and bases are counted. WIN fails on its own throughput clause, which is correct, but the 32 to 42 GPU-hour contest would already be spent. An earlier outcome: the development headroom check shows less than 3 points over HG7 at 7 MB, because the p65 to p73 results suggest the remaining gap to fp32 state is small at 9 MB (H9 ties gradient plans).

Also unaddressed: the 3-point margin against a +/-3.9 point half-width at 512 items makes the test inconclusive unless the true gain is about 7 points.

Verdict: strongest omission is HG7 (and the per-head DP) as the locked incumbent, plus kernel cost and the exact-recurrence error of the erase prediction.
```

Author's answer to the attack (revises the candidate above; the revision supersedes conflicting fields):

## K1

- **title** — Spend the 7 MB Gated DeltaNet state budget on recent off-subspace writes or HG7
- **root_question** — The original serving decision is whether to replace the best deployable state codec on frozen Qwen3.5-4B W4/K3 with a key-side codec that retains recent off-subspace writes. HG7 makes the decision consequential. At the nominal 7 MB state target, it scored 53.5 on MATH development versus 46.7 for P52DB7, with gains of 6.9–8.3 points across three seed sets. Can the structural codec improve 16K correct completion by more than 3 percentage points over HG7 and every other eligible recipe at matched serving cost?
- **contribution** — A packed state representation that stores persistent key coordinates and a short ring of discarded write components. The cheapest decisive contrast starts with the saved HG7 plan and a packed cost test. It proceeds to paired accuracy only if the challenger can serve within the same resource envelope. The deployment question stays the same.
- **source_type** — Bridge between a project observation and published accounts of state compression.
- **source** — E-0096 p4 gives the damage anchor. PACE48 lost 19 points to FP32 state on the fixed engine path, with the loss accounted for by unfinished thinking. The reported concentration of key energy motivates a fixed key basis, while Plane shows that a shared basis and adaptive residual can preserve short-output quality. GGA+PW already shows that preserving recent writes can beat buying more bits for historical state. The open question is whether preserving just the recent **key complement** buys more correct long completions than HG7, which already preserves recent writes. [Key dimensionality](https://arxiv.org/abs/2612.21548), [Plane §4](https://arxiv.org/html/2612.02307#S4), [GGA+PW](https://arxiv.org/abs/2610.39931)
- **first_pass** — Keep the original key-side intervention and lock the actual P69HG7 plan before development. Add a same-dtype static projection that spends the ring bytes on permanent rank, plus the strongest feasible published or internal alternative. Move packed eligibility, long-trajectory recurrence checks, and verdict sizing ahead of the accuracy run.
- **thesis** — Under fixed W4 weights, KIVI K3, engine settings, and 16,384-token generation cap, the ring earns adoption only by improving correct completion over the eligible recipe set. FP32 state on the same W4/K3 path is a diagnostic for recoverable damage.
- **hypothesis** — Keep \(Z=U^\top S\) and a four-entry FIFO of \((k_{j,\perp},d_j)\), where \(k_{j,\perp}=(I-UU^\top)k_j\) and \(d_j\) is the **committed** delta write. Carry the scalar decay product for each live entry. Contract the represented prior state with the current key to compute \(d_t=\beta_t[v_t-\alpha_t\widehat S_{t-1}^{\top}k_t]\). Update \(Z\), decay and append the ring, evict the oldest entry, then read the resulting represented state with the current query. Two value heads share the projected key and query work and the stored complement keys. Each keeps its own committed writes and decay weights. The prediction is that a short-lived complement preserves useful erase and read information better than spending the same bytes on additional permanent coordinates. A distinct intervention would maintain an adaptive key-side residual by merging directions at eviction. It can preserve recurring older directions, but it adds a rotation to the hot path and gives a less direct test of the short-lived-write hypothesis. Keep the FIFO for the first contest.
- **rival** — Lock **P69HG7** as the mandatory head-to-head and retain **P52DB7** as a possible cheaper winner. Load and verify the saved plans before considering any rerun of their allocation searches. Include p73’s **HX1017** in the initial screen. Its 55.8 MATH development score was 2.3 points above HG7 with reported uncertainty of ±2.0 points. That row is immediately usable for prioritization. Recover and charge loading the saved plan or assembling the recorded layer swap, then measure it on the common path. Also screen PACE, the same-basis higher-rank static control, and a frozen state-aware static projection with heterogeneous rank allocation. SPARE supplies the latter recipe and published evidence. A deployment comparison still requires fitting or importing a compatible basis and timing the packed path. [SPARE §§3–4](https://arxiv.org/html/2611.07552v3)
  
  Use Plane’s published 4B row immediately as evidence. It reports 6.655 MiB persistent and 7.611 MiB measured recurrent allocation at batch one, and its quality row uses 4K short-output evaluations. Local observation p6 records no port, and the release search found no runnable Plane artifact. A port would require basis fitting, kernel implementation, and target-path validation. Plane and its Spectral control stay unresolved until measured or excluded by a resource bound for the exact configuration. Apply the same distinction to simulated PACE-4 rows and any available packed PACE configuration. [Plane Table 1 and runtime accounting](https://arxiv.org/html/2612.02307#S4)
  
  ReplaySSM is the strongest newly found comparator for a recent-write buffer. Its released GDN implementation and Qwen3.5-4B benchmark make the first check artifact loading, format support, and byte accounting. Charge any W4/K3 integration, calibration, and target retest separately. An FP16 or FP32 full checkpoint alone costs 24 or 48 MiB per request here, so those configurations fail the state cap. A single NVFP4 checkpoint uses 6 MiB for codes before scales, its replay buffer, and scratch. Screen that configuration against the exact cap in bytes and verify target support. SketchSSM’s released kernel and calibrations can be inspected directly. Its published full-state checkpoint plus sketch must clear the same storage floor, even if the sketch saves traffic. A newly compressed checkpoint would need separate validation. HOLA uses a separate KV read path, and Tail-Replay reconstructs state on prefix-cache hits. Their reported rows cover different interventions and workloads. [ReplaySSM paper](https://arxiv.org/abs/2610.13778), [ReplaySSM release](https://github.com/Johnny-Liou/ReplaySSM), [SketchSSM release](https://github.com/SNU-ARC/SketchSSM), [HOLA §3](https://arxiv.org/html/2607.02303#S3), [Tail-Replay §3](https://arxiv.org/html/2608.30310#S3)
- **estimand** — For each locked eligible recipe, the paired difference in correct completion by 16,384 generated tokens on fresh MATH and ZebraLogic items, with equal task weights. Use paired seed keys and cluster by item. Keep a common engine, scheduler, workload, batch, prompt lengths, and scoring configuration. Apply the Suite’s 8K–32K RULER-hard guardrail separately.
- **poc** — First recover the incumbent artifacts and verify fresh item counts. Pin the state arena in bytes from the target configuration, the full peak cap, batch and length buckets, and a request horizon from the serving workload. Measure HG7 and DB7 first. Time the fused challenger state path with one shared projection per key/query group, small-vector contractions, scalar decay updates, and one ring-slot write. Profile actual DRAM traffic and scratch. Then measure the full packed engine with prefill, refills, and the same continuous-batching schedule. Check the attained peak and throughput before spending verdict GPU time. If HG7 or the challenger lacks a valid packed path, or a potentially eligible rival remains unresolved, stop the confirmatory run and record the specific missing measurement.
  
  Fit the deployment basis on disjoint long W4/K3 traces with equal weighting across position bands through 16K. Fit a 2K-prefix basis from the same traces and a token-count-matched sample spread over the full trajectories to separate length coverage from sample count. Compare all three on held-out long trajectories. Charge trace generation, extraction, fitting, and validation. Use p76’s 24 non-benchmark traces as an available calibration starting point after checking provenance and split, and retain separate validation traces. Run both codecs and FP32 state on the same 96 disjoint development items. An FP32 gap below 3 points weakens the investment case, but the FP32 score is a reference score, not an accuracy ceiling. Use development to estimate paired variance and attainable verdict cost. Freeze every surviving arm and the sample size before opening verdict results. [Calibration-window evidence](https://arxiv.org/abs/2612.12939)
- **win_kill** — **WIN:** Ship the challenger if its simultaneous paired lower bound exceeds +3 points against **each** eligible rival, including HG7. Require its RULER-hard macro lower bound above −1 point against each rival, and report every task and length. Require measured state arena and total peak within cap, at least 6,000 generated tokens/s per RTX PRO 6000, no throughput loss against the incumbent it would displace, and no increase in total GPU-hours at the pinned request horizon versus eligible rivals. Total GPU-hours include setup and actual prefill and decode. Freeze all eligibility and cost rules on development. A plausible unmeasured rival blocks a WIN unless its configuration can be excluded on eligibility.
  
  **Counterexample on the same units:** Suppose the challenger scores 61%, HG7 53%, DB7 47%, and eligible HX1017 60%. Suppose the simultaneous paired intervals are [+5, +11], [+10, +18], and [−1, +3], respectively. The challenger fits both memory caps, clears 6,000 tok/s with no incumbent throughput loss, has a RULER-hard lower bound above −1 against every rival, and ties HX1017 on total GPU-hours. An HG7-only accuracy rule would ship it. Against the full set, the memory, speed, retrieval, and cost clauses pass, and the accuracy clause fails against HX1017. An upper bound at exactly +3 leaves the verdict inconclusive under the strict rules.
  
  **KILL:** Retire the challenger for this cap and workload if any valid matched interval lies wholly below +3, or if a strictly cheaper qualified recipe establishes equivalence with a paired interval wholly inside [−3, +3] and passes the retrieval guardrail. Apply these rules to each eligible family: HG7, DB7, HX1017, static, PACE, Plane/Spectral, and any qualifying ReplaySSM or SketchSSM configuration. If a third recipe serves both workload settings and wins under the same terms, ship it. If several recipes are quality-equivalent, ship the least costly qualified common recipe. If HG7 scores 53 and the challenger scores 55 but misses memory or throughput, the packed screen rejects the challenger before the main run. Ship HG7 if it qualifies and remains the best established choice. If no recipe qualifies, there is no deployment at this cap. An interval crossing +3, an unresolved equivalence claim, or a missing qualifying comparator leaves the challenger unshipped and the incumbent in place where already qualified.
- **secondary** — With a zero initial state and a complete history, test exact-arithmetic equivalence to the dense recurrence. Run a second oracle that explicitly materializes the finite-history approximation and checks packed outputs at ring wrap and prefill/decode boundaries. At finite history, an expired matrix term lies in the key complement and can still contract with later keys. The resulting erase error changes later writes, including their persistent coordinates. On identical operands from held-out cap-hit trajectories, roll the packed and dense states forward independently from the start and measure erase prediction, committed-write and readout error across 0–2K, 2–8K, and 8–16K. Test erase-only and read-only removal of the complement with identical allocation and same-path no-op controls, and track free-running cap hits and correct completion. The erase mechanism predicts a late-horizon write-error increase when erase access is removed, even with complement readout intact. These checks address feedback directly. They do not use p65’s one-step proxy correlations to infer deployment accuracy.
- **arithmetic** — With BF16 \(r=16\), four ring entries, 384 shared key groups, and 768 value heads, the basis uses 1,572,864 bytes once. Per request, \(Z\) uses 3,145,728 bytes, shared complement keys 393,216, head-specific writes 786,432, and FP32 decay weights 12,288. That is **5,910,528 bytes at batch one** before ring indices, padding, scratch, and other runtime allocations. Allocate permanent rank in the static control using the same live-batch accounting. The historical 3,175–4,452 tok/s p6 measurements are from other plans. Even the later 3,672 tok/s plan would project to only about 5,923 tok/s if its reported 38% state-step share vanished and everything else stayed fixed. This projection motivates an early engine check. No packed challenger result exists yet.
  
  At 20% paired item discordance, 512 items give an ordinary 95% half-width of about 3.9 points. For 80% power to clear +3 when the true gain is +7, the planning approximation is \(n=0.20(c+0.84)^2/0.04^2\), about 980 items at \(c=1.96\) or 1,660 at an illustrative simultaneous critical value of 2.8. A true +5-point gain takes about four times as many items. Estimate variance and the simultaneous critical value from development, then price each surviving arm from its measured token counts, scoring, prefill, decode, and build costs. The original 32–42 GPU-hour figure and the fresh manifest count remain unverified. If available items or GPU time cannot support the required precision, stop before the verdict and record the attainable interval width. A larger verified manifest, sufficient GPU time, or independently demonstrated lower paired variance would reopen the run.

```repair
repair:
- id: "K1"
  answers:
  - "HG7 and per-head DP omitted -> P69HG7 is mandatory, P52DB7 remains eligible, and HX1017 plus the published rivals enter the same screen."
  - "Exact recurrence after expiry -> the finite-state oracle and cap-hit rollouts measure the feedback from omitted complement terms into later writes."
  - "Uncharged kernel compute and bandwidth -> measure the fused state path and full packed serving schedule before verdict accuracy."
  - "Uncharged basis and calibration length -> compare 2K prefixes, matched-token long sampling, and full long traces, and charge fit and validation."
  - "Cheaper outcome and weak headroom -> packed eligibility comes first, cheaper equivalent recipes can ship, and FP32 serves as a development diagnostic."
  - "512-item precision -> power from paired item variance and simultaneous bounds; require a verified manifest and budget before launch."
  changed: "Shared complement-key storage and fused ring contractions, a locked HG7 head-to-head with an artifact-first all-rival contest, and pre-verdict cost and precision gates."
  dropped: ""
```

```searches
Through 2026-12-18
Recent GDN writes and checkpoint replay — GGA+PW, ReplaySSM paper and release, SketchSSM paper and release, HOLA §3, Tail-Replay §3.
Static and adaptive comparators — SPARE v3 and FLA implementation RFC search; Plane Table 1, runtime accounting and artifact search; packed PACE evidence.
New basis checks — Beyond the Calibration Window, Table 5, for calibration-length sensitivity.
Local targeted checks — observations.md for HG7, P52DB7, HX1017, serving rates, and p65/p74/p76; CHARTER.md for the serving constraints.
```

## K2
- title: Where low-bit recurrent-state damage lives in long reasoning: built-up state error, ongoing rounding, or the generated trajectory (state-rebuild branching test)
- root_question: When a hybrid model with a low-bit GDN state wanders to the output cap, is the damage carried by the error built up in its state, so that rebuilding the state once from the stored tokens at a single rounding restores termination; by rounding still to come; or by the text already generated, so that only preventing entry helps? The smallest difference that matters is +5 accuracy points on still-open generations.
- contribution: If the state rebuild wins: in hybrid models, long-generation loss under low-bit state is mostly accumulated state error that can be erased without memory, so serving stacks can periodically rebuild the recurrent state from the token history, trading prefill compute for bits at equal memory. Allocation methods (GGA, STEPQuant, our DP) should then price error accumulated since the last rebuild, not over the whole trace. If the branch shows the fp32-state continuation does not help either, the failure is set by the trajectory, and state-precision methods can only act before the wandering starts.
- source_type: bridge (our observation x a paper's account)
- source: (1) obs p71 (12-17): at 7 MB, wrong answers are 94-96% hits of the 16,384-token cap; cap rate tracks accuracy (H7 0.598 / DB7 0.508 / HG7 0.435). This defines the endpoint and the units; without it the endpoint would be accuracy alone. (2) obs p72 + p76: trace divergence H7 vs DB7 appears only after 2K tokens and keeps rising; H7 is worse on all 24 calibration traces, only after 2K. This sets the branch point t0=4096; without it t0 is unanchored. (3) obs p74: the carried state drifts 0.14-0.29 relative to a token-by-token replay, read as 1-ulp chaos. This makes the rival 'state difference is harmless chaos' concrete; without it the rival is weaker. (4) obs p60: fp16 per-token rounding without the write queue loses about 3 points; 8 bits with the queue equals fp32. Per-token rounding damage is real but its locus is unknown. (5) arXiv:2610.15139 §periodic reset: zeroing the state every K steps cuts excess NLL 5.47->3.38 at INT4. This is the nearest prior that interrupts error build-up, but it throws the content away; without it the novelty claim is unanchored. (6) arXiv:2601.05693 / arXiv:2612.11997: loops are sustained by attention over repeated text, and forcing an answer recovers a median of only 20% of compression loss. These supply the trajectory rival; without them the trajectory rival is only our assumption. Single-domain caveat: (1)-(4) are our measurements on one model (Qwen3.5-4B W4, K3).
- first_pass: stage-1 entry 3 (loop: state vs attention swap). Changes from the second source: the failure is mostly wandering to the cap (16-gram repeat 0.13 vs 0.07), not tight loops, so the endpoint is termination and accuracy, not loop exit. p74 shows a cheap token-replay path exists. A third arm separates past error from future rounding. The rebuild arm turns the diagnostic into a method candidate.
- thesis: new: does low-bit state damage in long generation accumulate in a way the stored tokens can erase? If so, can periodic state rebuilding replace bits as the equal-memory lever? This serves D1 (state side) and the cost model (lht1: is the right horizon the time since the last rebuild?).
- hypothesis: Mechanism H-acc: every per-token rounding adds error that the GDN transition carries forward, so after t tokens the state holds the sum of those propagated errors. Our observations put it after 2K tokens (p72). This built-up error, not the visible text, biases the model away from closing its reasoning. Prediction on generations still open at t0=4096 in DB7 7 MB runs: rebuilding the GDN states from the same tokens through a pass with fp32 state, rounding once to the plan widths and then continuing with the same codec (arm RQ) recovers >=40% of the accuracy gap between full-precision continuation (FF) and deployed continuation (QQ), and at least +5 points absolutely. Rival accounts give different splits on the same units. H-fut (only rounding still to come matters): RQ ≈ QQ < FF. H-traj (the text at t0 already traps the model): FF ≈ RQ ≈ QQ.
- rival: The strongest rival is H-traj (arXiv:2601.05693 attention self-reinforcement; arXiv:2512.12895 learned correlated errors; arXiv:2612.11997 forcing the answer recovers only 20%), together with the p74 reading that state drift is harmless chaos. Prediction: FF − QQ ≈ 0 and RQ − QQ ≈ 0 on the open traces. One outcome possible under it that WIN excludes: RQ − QQ = +1 ± 2.5 points with FF − QQ = +2. WIN needs a lower bound > 0 and >= +5 points, so it fails. Counterexample test: can H-traj fire WIN through artefacts? (i) Selection on the outcome: units are chosen as 'open at t0' without looking at the eventual cap, and QQ is resampled with the same new seeds as RQ, so any regression to the mean hits both arms. (ii) KV confound: RQ keeps the deployed K3 KV and replaces only the GDN states, so a KV difference cannot produce the gap. (iii) RNG: paired seeds, two continuations per trace, inference clustered by trace. No surviving counterexample found. Cheapest existing fix that could remove the deficit: more state bytes (the cliff at about 7-8 MB, obs line 235). The question is whether compute can stand in for those bytes.
- estimand: Paired difference in final accuracy (finalize87; capped = 0), RQ − QQ, over continuations from t0=4096 of DB7 7 MB generations still open at t0, with the FF − QQ span as denominator for the share.
- poc: Units: P52DB7 dev generations (120 items x seeds 6-9, W4 AWQ, K3 KV, GGA+PW codec at 7.00 MB), saved gen_ids; eligible = open (no </think>) at 4096 tokens. Expected about 300+; this count is not measured and is checked first. Arms from the same prefix: QQ = deployed state rebuilt by token-by-token codec replay (p74 path, validated), continue with the codec. RQ = GDN states rebuilt by prefill of the prefix with fp32 state, one rounding to the plan widths, deployed KV kept, continue with the codec. FF = fp32-state rebuild, continue with fp32 state. Two continuation seeds per trace, same seeds across arms, sampler as Suite v1, cap 16,384 total. Scorer finalize87 plus cap flag. Precision: about 600 paired continuations, trace-clustered SE about 2.5 points (assumed paired-difference SD 0.6). Smallest slice first: seeds 6-7 only (about 150 traces), about 4 GPU-h on 2 gs15 GPUs, within one 4 h cycle; full set about 8 GPU-h. Feasibility fact to check first (cheap, no GPU): can the vLLM in-process harness prefill a prompt with fp32 state and then switch the codec on at decode? fq125 apply_prefill currently rounds at chunk boundaries. If not, use prefill rounding at the 16-token boundaries the harness already has (p74), and record that as a weaker RQ.
- win_kill: WIN (the action differs): RQ − QQ >= +5 points with a 95% lower bound > 0, and >= 40% of FF − QQ. Then run the method contest next: rebuild every R=4096 tokens on the DB7/HG7 plan versus the incumbent HG7/DB7 plan with more state bytes, at equal measured peak memory (rebuild workspace included). Throughput is charged (>= 6,000 tok/s target, D-126), on fresh items. KILL-fut: RQ − QQ 95% upper bound < 0.4 x (FF − QQ) and FF − QQ >= +5. This retires state reset or rebuild for long generation (including 2610.15139-style periodic reset) on this hybrid at 7 MB. Allocation must then price future rounding (the lht1 forward cost). KILL-traj: FF − QQ upper bound < +5. State precision after 4K cannot rescue these generations, so the cost model weights early positions and entry into wandering (first-passage). Inconclusive intervals are reported as such. The causal test must come first: the rebuild method's compute cost (a T²/2R prefill overhead) is only worth engineering if RQ recovers.
- secondary: Termination rate (cap flag) per arm. 16-gram repeat rate after t0. State drift ||S_carried − S_rebuilt|| / ||S_rebuilt|| per layer at t0, against which continuations recover (does drift size predict recovery, or is it the chaos p74 assumed?). Repeat at t0=2048 versus 8192 on one seed to see whether recovery shrinks with branch depth, as H-traj predicts once wandering text has built up.
- arithmetic: Tokens: about 600 continuations x 3 arms x <= 12K tokens (mean about 8K assumed) ≈ 15-22M tokens. At the p59 rate (34M tokens / 11.4 GPU-h ≈ 3M tokens per GPU-h, vLLM fake-quant), about 5-7 GPU-h for the full set and about 3-4 for the first slice; rebuild prefills are negligible (4K tokens each). Memory: all arms at the same 7 MB state; RQ adds only transient fp32 workspace for one layer of states during the rebuild pass (about 2 MB per sequence, not stored). Borrowed sizes: the FF − QQ span is assumed to be 20-30 points on open traces, from DB7 46.7 versus fp32-state 76-80 on all items (obs p60/p69, same pipeline, different subset); not measured on the open subset, which is what this experiment measures. Margin +5 points = 2 SE at about 600 pairs.

Pre-gate attack on K2 (quoted):

```attack
A fresh pending-write queue can improve future rounding. At token 4,096, suppose the carried and rebuilt GDN matrices agree in the directions that matter for closing the answer. QQ inherits a populated PW queue. RQ starts with an empty queue because the fp32 prefill and one-time encode create no backlog. When the codec processes the next write, a queued residual in QQ can push it across a rounding threshold and suppress a likely closing token. On some prefixes, that one token choice sends the continuation wandering to the cap. RQ avoids those early misses, while FF also avoids rounding misses later in the continuation.

On the same still-open MATH dev prefixes with Qwen3.5-4B W4 AWQ and K3 KV, suppose QQ, RQ and FF score 30%, 42% and 50%, with cap-hit rates of 60%, 48% and 40% at 16,384 tokens. RQ gains 12 points and recovers 60% of the FF gap. With the planned 2.5-point standard error, its 95% lower bound is about +7 points. The WIN fires even though no accumulated error in the carried matrix drives the result.

Add one arm that starts from QQ and empties only its PW queue at token 4,096. Keep the matrix codes and scales, allocated 7 MB, K3 KV, codec and paired seeds fixed. The queue account predicts roughly 42% accuracy and 48% cap hits. If this arm stays near QQ while RQ wins, the queue reset alone cannot explain the recovery.
```

Author's answer to the attack (revises the candidate above; the revision supersedes conflicting fields):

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

