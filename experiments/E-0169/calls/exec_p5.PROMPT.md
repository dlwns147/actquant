# Trial of process/ideas/1219-1822-G_80-S1-2 (fixed text, written by scripts/idea.py from the selection: never edit it)

Basis: selection process/ideas/1219-1822-G_80-S1-2
Method: selected process/ideas/1219-1822-G_80-S1-2
Plan step: 1219-1822-G_80 S1
Question: At the same state-byte cap, does conditioning selection on a teacher reasoning prefix or carrying the rounding residual improve held-out answer ordering and accuracy beyond its matched control and the strongest scored plans?
Goal metric: Pairwise plan-ordering error and simultaneous item-clustered 95% accuracy contrasts on MATH and ZebraLogic, with RULER-hard retrieval reported separately. Count capped answers as wrong at the fixed 16,384-token generation cap.; useful margin +4 pp MATH a−b design target, 0.812 projected power in the original four-arm design. Archive Spearman ≥0.91 confirms and ≤0.64 refutes in that archive. Prospective ordering and retrieval margins are unknown. See evidence.md §8 and E-0162 p1. The expanded contrast family changes projected power as shown in precision.
Contrast: Run published two-stage G7 first, then DB7, the locked E-0168 promotion sham and replay-search plan, current A1 and its empty-history control, and current B1 and its random-sign carry control. All eight use Qwen3.5-4B, actquant asymmetric-clipped AWQ W4, fixed K3 g128, the real 128-token cache path, the same verdict prompts and decoding settings, and the same state cap. Keep PW-S8 except for B1 and its control at width 2. For A1, freeze DB7, the prior replay-search plan denoted B1 in A.md, a, b, c, d, HX1017 and G7 as candidates. Replay the bf16 teacher reasoning midpoint rounded down to a 128-token boundary into each candidate's own cache, then sample with two common seeds and the remaining generation allowance. On 512 disjoint traces, select the minimum prompt-mean missing-exit fraction, breaking ties by Eq. 8 then name. Score the selected plan from the original prompt at verdict. For current B1, keep DB7 widths, use seven pure-write slots and one carry slot on width-2 heads, feed the decayed prior carry into the unchanged encoder, and store the leading re-rounding residual component as FP8 u and σv after two warm-started power iterations. Initialize the carry to zero at the start of each sequence. Freeze plans, controls, forecast ranks and rival forecasts before opening any verdict scores.
Reference: DB7 remains the local incumbent under the E-0168 winner rule. It scored 53.23% MATH, 66.85% ZebraLogic and 91.28% RULER-hard. Include the strongest observed challengers: the prior promotion sham led MATH at 55.75% and tied for the 91.33% retrieval lead, and the prior replay-search plan led ZebraLogic at 68.59%. G7 scored 25.43%, 29.12% and 91.17%, respectively. These scores are from result.md lines 236–243 on the E-0168 reference runner.
Controls: A1's empty-history selector uses the identical candidate set, calibration prompts, two continuation seeds, missing-exit statistic and tie-break from the original prompt with the full 16,384-token allowance. B1's sham uses the same seven-plus-one queue, residual calculation and power iterations, and substitutes independent seeded random-sign unit factors at the same σ before FP8 storage. DB7 provides the unchanged eight-write-queue comparison. Share G7, DB7 and both prior scored challengers across the two comparisons.
Units: Use 930 MATH items × 2 seeds and 546 ZebraLogic puzzles × 2 seeds, plus 600 greedy RULER-hard cases in the same 12 task-by-length cells × 50. Replace set A and the prior retrieval IDs because E-0168 p3–p4 scored those verdict units. Draw fresh MATH IDs from the E-0162 unscreened pool using an accuracy-blind A0 length screen and the prior A0-stopped strata. Match the ZebraLogic grid mix on fresh IDs or fresh instances of the same grid and clue-generation protocol, including forty grids with both dimensions 4–6. Audit IDs and normalized prompts against prior scoring, smoke and calibration inputs before locking. Pair engine seeds 162001 + item index and 162002 + item index across all arms. Report the MATH A0-stopped selection and ZebraLogic grid mix. Fresh ZebraLogic and retrieval manifests still require verification.; untouched, never read here: Unknown. No unread confirmation manifest is established by the records.
Precision: E-0162's two-seed high-variance proxy gives MATH paired SE 100 × sqrt((0.0360 + 0.2049/2)/930) = 1.22 pp and ZebraLogic paired SE 100 × sqrt((0.0184 + 0.2715/2)/546) = 1.68 pp. E-0168 MATH comparison SEs were about 0.98–1.30 pp. For 11 prespecified accuracy contrasts per task, a conservative simultaneous critical value of about 2.84 gives half-widths of about 3.46 pp on MATH and 4.77 pp on ZebraLogic. At +4 pp the high-proxy MATH power is about 67% with that critical value. A half-panel gives MATH SE about 1.73 pp and half-width about 4.91 pp, so use the full locked panel for the useful-margin verdict. Resample paired items with both seeds kept together. Report ordering errors on all predeclared pairs and separately on pairs with resolved accuracy signs, including tie counts and denominators. Ordering and retrieval precision are unprojected.
Budget: 64 GPU-h experiment cap and 6,998,368 B state ledger per arm. Replace the original four-arm scoring estimate after adding the two shams and two scored challengers. At E-0168 p2's reference-runner rate, 8 × (930 + 546) × 2 × 0.000882 = 20.83 GPU-h. Allow 1.30 GPU-h for a 25% scoring-time increase on the two carry arms, and about 5.19 GPU-h for retrieval at 0.61 per arm with the same slowdown allowance. Add 25 for both A1 selectors including prefix overhead, 2.5 for carry engineering and parity, 2.5 for fresh MATH screening, and at most 1 for feasibility. Total about 58.3 GPU-h, leaving 5.7 for overruns and qualification. The timing basis used whole-prompt prefill, so qualify and time the required real chunked path before committing to the remaining spend. Use roughly four-hour wall-clock stages for feasibility, calibration and lock, then matched verdict batches. Count retries against the same cap.
Prediction: A.md forecasts A1 at 55.3 ± 3 pp MATH, 68.0 ± 4 pp ZebraLogic, and 91 ± 1% retrieval. B.md forecasts B1 at 59 ± 4% MATH and 75 ± 5% ZebraLogic vs the E-0168 promotion sham at 55.75% MATH, 67.77% ZebraLogic and 91.33% retrieval, the prior replay-search plan at 54.62% MATH and 68.59% ZebraLogic, and DB7 at 53.23% MATH and 66.85% ZebraLogic, result.md lines 239–243.
Contribution: new — A1 selects among frozen complete plans by conditional free-running exit survival vs Eq. 8 additive selection and the prior forced-text JS search. B1 feeds the rank-one re-rounding residual back into width-2 state updates vs DB7 discarding that residual on every encode.; source: process/ideas/1219-1822-G_80-S1-2/select.md
Stop if: Spend at most 1 GPU-h initially on non-verdict checks. Smoke each runnable arm on one item and verify the real 128-token chunk-to-decode path, G7 pivots, and queue rollover against the corresponding reference, including the new carry. Drop the carry pair if the frozen non-verdict gate shows less than 50% reduction in lost evicted-write energy. Stop before opening verdict scores if the fresh common manifests cannot be locked, codec parity or the byte ledger fails, or measured costs project more than 64 GPU-h. E-0168 p2's 3,996/4,679 tok/s for DB7/G7 is a separate deployment result against the 6,000 tok/s requirement.
Analysis: E-0168's drift screen lost 4.46 pp MATH to its sham and added 4.41 pp of cap hits. Its replay-search plan gained 1.40 pp over DB7 with a simultaneous upper bound of 3.98 pp. Neither result tested midpoint-conditioned free continuation or residual feedback. A.md's example changes the empty-history choice from DB7 to d on exit counts of 1/2 missed versus 0/2, with the midpoint ordering still open. In B.md's normalized example, 0.10 + 0.30 = 0.40 stays in the same quantization bin, while feeding back 0.40 makes the next offset 0.80 and crosses the half-step. The verdict tests whether either intervention improves fresh answer ordering and accuracy beyond its control.
Derivation: none — the remedies' causes and equations are below and in process/ideas/1219-1822-G_80-S1-2
Feeds: not math — a scored trial of a method; a missed prediction goes back to its author
Grounding: process/ideas/1219-1822-G_80-S1-2/evidence.md
Already measured: process/ideas/1219-1822-G_80-S1-2/evidence.md, failed attempts
Advances: G-80 — test
Plan: the goal's final score of every arm on the same units, in this one call

Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.

Decision:
- A remedy gains at least 4 pp MATH over the prior promotion sham and has simultaneous lower bounds above zero against its own control, DB7 and all prior benchmarks in the trial, with improved ordering on resolved pairs and no resolved ZebraLogic or retrieval loss -> advance it to confirmation on an unread manifest.
- Both remedies meet the advance rule -> use the direct paired MATH contrast to establish a useful winner. If their scores lie within two paired SEs, choose the cheaper qualified remedy and leave their scientific rank unresolved.
- A matched control wins, or the simultaneous interval rules out the registered useful mechanism gain -> credit the control for the supported outcome. Apply A1's registered +1 pp upper-bound and ordering rule, or B1's +2 pp upper-bound or 3 pp cap-reduction rule, as applicable.
- A prior plan wins, or neither remedy clears the advance rule -> retain the strongest established plan. Report an ordering-only or accuracy-only gain as such. A resolved ZebraLogic or retrieval loss blocks advancement.
- The intervals span the useful-gain decision, the ordering signs remain unstable, or retrieval cannot resolve the required comparison -> report too imprecise to tell and leave that claim open.
- A non-verdict gate fails -> record the measured blocker and the affected unscored arms. Continue an independently qualified remedy when the common path, manifests and budget permit.

## Remedy A1
- name: Conditional reasoning-exit survival
- cause: C1. Drift screening and mean teacher JS misprice persistent exit suppression. A1 lost 4.46 pp MATH to its sham with 4.41 pp more caps. E-0153 p5 attributes 48.2% of historical net excess caps to traces already stating the correct conclusion.
- objective: Minimize prompt-mean probability of failing to emit </think> by token 16384 after replaying the same bf16 teacher reasoning midpoint into each candidate's own cache.
- changed_choice: Freeze DB7, B1, a, b, c, d, HX1017 and G7. Use 512 disjoint teacher traces, midpoint prefixes rounded down to 128 tokens, two common continuation seeds, original decoding settings and remaining horizon. Select minimum missing-exit fraction, breaking ties by Eq. 8 then name.
- incumbent_choice: DB7 minimizes additive Eq. 8 error. B1 minimizes complete-plan forced-text JS. Neither conditions the choice on subsequent reasoning exit.
- example: E-0168 smoke Zebra lgp-test-3x5-39 and MATH counting_and_probability/6, initial-history special case. Eq. 8 chooses DB7. DB7 misses 1/2 exits, d misses 0/2 at identical bytes, so survival chooses d. Midpoint ordering is unmeasured.
- predicted: MATH 55.3 ± 3 pp, ZebraLogic 68.0 ± 4 pp, ordering error 20 ± 10%. Estimates use E-0168 DB7 plus 0.482 × 4.41 pp MATH and 0.482 × 3.11 pp Zebra with conservative rounding. Retrieval 91 ± 1%. Development-panel-equivalent forecasts.
- rival_predicts: If early search dominates, remedy and empty-history control both approximately DB7 at 53.2% MATH and 66.9% Zebra. Under C1 the control forecasts 54.2% and 67.4%, assuming half the conditional gain.
- falsifier: Retire the conditional advantage if its simultaneous upper accuracy bound versus empty-history selection is below +1 pp on MATH and ordering does not improve, or if improved exit survival accompanies significantly worse answer accuracy.
- control: Identical candidates, prompts, seeds and exit statistic from the original prompt without teacher reasoning replay.
- nearest_method: RTAQ, arXiv 2611.37751, protects termination experts in weight allocation. This prices conditional free-running exit survival of complete recurrent-state plans.
- cost: Approximately two engineering days. Both selectors require 16384 continuations, about 14.5 GPU-h at E-0168's 0.000882 GPU-h per generation before prefix overhead. Allow 25 GPU-h calibration, 20 verdict and 10 qualification, 55 total projected within 64. State at most 6998368 bytes. No runtime additions. Reference throughput approximately 4000–4700 tok/s, still below the packed deployment target.

## Remedy B1
- name: Rank-1 lost-update carry in the PW queue
- cause: C1 refined by the trial: the loss is content lost at re-rounding, not norm growth (A1 −1.94 vs forecast +3; sham beat A1 by 4.46 pp; E-0158 norm-fixing oracle worsened direction error 0.71 vs 0.41). GGA+PW-S8 re-rounds every token (X_t = Q_t(A_t X_{t−1} + W_t), lup1); at width 2 an evicted write w with |(b−c)/Δ + w/Δ| < ½ is erased, so 491 DB7 heads lose updates and keep old error, whatever the widths (E-0054 error feedback 0.380→0.610 GSM8K; arXiv:2611.38968 round-to-nearest erasure)
- objective: For each width-2 head: U_t = A_t(X_{t−1}+C_{t−1}) + W_t; X_t = Q_t(U_t) (unchanged encode); R_t = U_t − X_t; C_t = σ u vᵀ = leading singular component of R_t by 2 warm-started power iterations, stored as FP8 u, σv in one queue entry; queue 7 writes + 1 carry; ledger 6,998,368 B, widths = DB7
- changed_choice: 1) take DB7 widths unchanged; 2) on width-2 heads replace queue slot 8 by the carry entry; 3) each step add the decayed and erased carry before encoding, compute the residual, keep its rank-1 part in FP8; 4) gate on non-verdict traces: lost evicted-write energy cut ≥50% or stop; 5) lock and score with DB7 and the control
- incumbent_choice: DB7 (GGA+PW-S8 codec): discards the residual R_t every step; a write inside the dead band is lost for good
- example: Coordinate with offset (b−c)/Δ=0.10 and write w/Δ=0.30: DB7 |0.40|<½ → X=c, write lost, every later step the same; carry → C=0.40Δ, next step 0.10+0.30+0.40=0.80>½ → code moves one step toward the writes, C=−0.20Δ. Answer level: item 1072, DB7 states −665 and re-checks to the cap
- predicted: Carry 59 ± 4% MATH, 75 ± 5% ZebraLogic (+6/+8 pp over DB7, guess: about a fifth of the C1 share), cap share ≥5 pp below DB7; DB7 53.23/66.85 (E-0168 p4, measured)
- rival_predicts: If the cause is wrong: carry ≈ control ≈ DB7 + 0–2.5 pp (any perturbation moves about 2.5 pp, E-0168 sham); DB7 53.23% MATH, 66.85% ZebraLogic
- falsifier: Carry − control simultaneous 95% upper bound < +2 pp on MATH, or carry cap share not at least 3 pp below the control's
- control: Same 7+1 queue with the slot holding a random-sign rank-1 matrix with the carry's σ: same perturbation and run time, no lost-update information
- nearest_method: Preserving Updates (arXiv:2610.15709) LRB keeps recent writes in an FP16 low-rank bypass (+0.38–0.76 bits) and BDR nudges rounding toward the update, 4-bit only; this keeps the rounding residual itself as error feedback (PowerSGD-style rank-1, arXiv:1905.13727) in one FP8 slot of the existing PW ledger at width 2. arXiv:2611.38968 error feedback stores the full FP16 residual (16 bits per state element)
- cost: Patch ref163.py and gdn126s class kernel plus parity (about 2.5 GPU-h), gate 1 GPU-h, scoring 3 arms about 7.8 GPU-h + RULER-hard 1.8: about 13 GPU-h of 64; same 6,998,368 B; about 4 extra 128×128 matrix-vector products per width-2 head per token, about −20% tok/s (3,996 → about 3,200, guess); needs a fresh locked manifest (set A already read)

Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a remedy cannot be built as written, stop and report it.
<!-- end of the fixed text -->

## Operations
Preflight: first stage — one unit of every arm through the whole path to the final score, on the machine and environment of the run; deployment conditions do not stop it
(add: the `Resources:` line, start from, paths, GPUs, site notes)

---
# Probe executor: run E-0169 probe

You run one development probe (no prereg lock, no full run, no `report.md`), write `experiments/E-0169/results/probes/pN.md`, and stop. Run every command from the project root. Never run held-out evaluation units.

**One non-interactive turn.** When you end, your process exits: background Bash tasks or pollers are refused. Wait in the foreground only up to ~20 min total (each sleep loop <= 10 min, one blocking wait on the end marker); anything longer is a detached job (`spawn`) handed over in `pN.md` with its run id, then end.

**Batch to save turns.** Send independent reads/checks/edits in one message; chain dependent steps in one script that stops on first failure and prints counts, failing line and log path.

**Start from the brief.** Begin at its "Start from" block; open other files only when a named dependency needs them. Write only inside `experiments/E-0169/` (`code/`, `results/`, `jobs.jsonl`) unless the brief names project code; never edit the kit (`PROCESS.md`, `prompts/`, `scripts/`, `hooks/`). Never edit a file a running job reads.

**Analysis rule.** Never judge by average alone. Break metrics down by task, model, setting and constraint, and inspect real outputs (tokens, lengths, failure types, examples) and model signals (logits, margins) where available.

**Harness, setup check and screen.**
- Reuse the family harness (`Start from` or `experiments/E-0169/code/harness/`) with arguments; tag its version in `pN.md`. Skip arms whose outputs already validate for the same config.
- **Preflight first** (the brief's `Preflight:` line): one unit through every stage to the final number, in the environment and on the kind of machine the run will use, before you prepare or launch anything large, with the launch's own command and configuration (only fewer units). Then multiply its measured size and time by the whole run and compare: peak storage with the free space now (the brief's `Resources:` command), GPU-hours with `python3 scripts/budget.py E-0169 --plan <GPU-h> --cap <cap>` (exit 1 = over), again before every later launch; what does not fit is not started (`status: prepared`, with the numbers). It fails -> fix what is yours to fix and try once more; else stop, `status: failed`, with the cause. Never end after only reading and checking inputs: do the first stage.
- Before any grid: run one smoke that checks paths/imports/inputs/memory, reference-vs-self = 0, no-op arm ~ 0, signal > 2 SE on a few units, exact input/control identities (path, size, mtime/hash, split), and wall-clock ETA. Record under `Inputs` in `pN.md`. On any failure, stop with `status: failed` and do not launch the grid. Apply `Stop if:` the same way between stages.
- Screen every arm on a small slice (32 units default) before running all dev units; stop degenerate arms (mostly capped/looping) unless measuring that behavior.
- Batch evaluations (same padded batch shape across arms), cache shared prefixes, and shard across assigned lanes. Report units/s, GPU use and wall time per arm. Read/download models and data only in the brief's `Assets` / `Download` paths.

**Brief kinds:**
- **prepare-only**: write and smoke code, record exact launch commands/GPUs/ETA under `Launch` in `pN.md`, `status: prepared`.
- **prepare-and-launch**: same, then launch on free assigned lanes (`jobs.jsonl` below), `status: launched` (or `prepared` if busy).
- **fact probe / First test / trial**: run the exact arms and controls on the named dev units; report per-unit/level numbers, paired differences with SEs, and every comparison made; end `pN.md` with `status: probed` (or `failed` and why).

**Jobs (`experiments/E-0169/jobs.jsonl`):**
1. Before launching, append a line with `run_id` (`E-0169-pN-<what>`), `launched` (local ISO time), `where`, `gpus`, `gpu_ids`, `gpu_type`, `log`, `cmd`, `code_rev`, `status: "running"`, `host` (`hostname -s`), `eta` (local ISO time), plus `artifact_digest`/`build_host_type` for shared artifacts and `supersedes`/`failed_because`/`changed` for reruns. Then launch, then append `{"run_id": ..., "event": "submitted", "job_id": ...}` (or `"pid"`). Never edit existing lines; update ETA with `{"run_id": ..., "event": "eta", "eta": ..., "why": ...}`.
2. Use only the GPUs assigned in the brief (`CUDA_VISIBLE_DEVICES`) or SLURM. Check `watch.py --lanes` first. Release GPUs as soon as your last run on them ends by appending `{"exp": "E-0169", "event": "release", "lanes": "...", "call": "...", "at": "..."}` to `jobs.jsonl`. On a Slurm login node run only editing, submitting and short serial checks (<= 10 s); heavier work goes to a CPU job.
3. Every job records its own end and exits with its workload code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0169/jobs.jsonl; exit $rc' > <log> 2>&1`
   Start detached local jobs with `source scripts/kit.sh; spawn <log> <log> bash -c '...'`, never `nohup ... &`.

**Cleanup:** delete temporary files before ending (`python3 scripts/unused.py <path>` first) and list kept/deleted paths under `Cleanup` in `pN.md`.

# This call (p5): finish the launched trial — collect and analyse as locked
Basis: retry exec_p4.PROMPT.md
Failed because: not a failure — p4 ended at the launch by design (results/probes/p4.md: "status: launched"); the queue has since ended (gs15 p4/jobs_remote.jsonl), 5 RULER lines deferred by the user (G-99); changed: this call only collects and analyses as locked
Preflight: none — stored rows only, no generation path can fail
Plan: finalize the scored trial of 1219-1822-G_80-S1-2, then the PI's reading and replan
Already measured: all 30 MATH / ZebraLogic verdict lines of queue_score169.txt ended (gs15 /SSD/actquant_rloop/E-0169/p4/jobs_remote.jsonl); the 5 RULER lines were NOT run: the user deferred long-input tasks (process/goal_sources.md G-99, 12-20 05:0x), so claims/<plan>_ruler hold a DEFERRED file.
Analysis: the lock fixes the contrasts and the critical value (2.576); what is missing is only the collection and the run. RULER enters as "not measured (deferred by the user)", never as a pass.
Derivation: none — a locked analysis, no new model
Stop if: any verdict line is incomplete (rows short of 930 / 546 per seed and plan) or a lock hash differs from results/lock/LOCK169.sha256.json -> report the gap, compute nothing.
Resources: none; writes 1 GB to /SSD/actquant_rloop/E-0169/p4, free 339 GB (df -h /SSD on gs15); gpu_h 0 of 64

Work (inside aqrl_main on gs15: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`):
1. Verify the lock hashes (LOCK169.sha256.json) against the files used; list any difference.
2. Completeness without reading accuracy: `collect169_p4.py ... --check` over /SSD/actquant_rloop/E-0169/p4/score (the p4 run folder; p3/score is the older path in p3.md).
3. Collect rows, then run `analysis169_p4.py` exactly as locked with the RULER input absent; if the code requires the RULER file, pass an empty one and mark every RULER field "not measured (deferred, G-99)" in the output. Run `pairs12_169_p4.py` (12 fixed pairs).
4. Also report, as the lock says, per task: accuracy, cap share and accuracy among finished items per plan, and the length-bin table.
5. Write results/probes/p5.md (Answer first: the 5 contrasts per task with simultaneous intervals, the forecast scores of each frozen order, cap shares; then the exact commands), copy analysis169.json, pairs12 and a cap table into results/p5/, append run lines to jobs.jsonl, `status: done`.
Never edit E-0168/E-0170 folders or any locked file; do not open E-0170's rows.
Preflight: none — stored rows only, no generation path can fail
