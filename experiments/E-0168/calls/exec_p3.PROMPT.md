# Trial of process/ideas/1219-1822-G_80-S1 (fixed text, written by scripts/idea.py from the selection: never edit it)

Basis: selection process/ideas/1219-1822-G_80-S1
Method: selected process/ideas/1219-1822-G_80-S1
Plan step: 1219-1822-G_80 S1
Question: At the 4.45-bit state cap, do growth screening or complete-plan replay improve held-out answer ordering and freely generated accuracy relative to their controls, DB7 and published GGA+PW?
Goal metric: Per-task pairwise plan-ordering error against freely generated answer accuracy, with simultaneous item-clustered 95% accuracy contrasts on MATH and ZebraLogic and RULER-hard retrieval accuracy alongside. Use the recorded answer scorers, count benchmark cap hits as wrong, and keep the 16,384-token generation limit. Freeze predicted orders before generation. Count a prediction tie as half an error and report verdict ties separately. Recompute verdict orders in paired item-cluster bootstrap replicates to show how many pair signs the data resolve.; useful margin +4 pp MATH a−b design target, 0.812 projected power for E-0162's original three-contrast family. The six-contrast family below projects about 0.74 power at the same useful gain. Archive Spearman ≥0.91 confirms and ≤0.64 refutes under its original rule. Prospective ordering and retrieval margins are unknown.
Contrast: Five plans, scored with G7 first, then DB7, A1, A1's sham and B1. All use Qwen3.5-4B, actquant asymmetric-clipped AWQ W4, fixed K3 g128 KV, PW-S8, the same real 128-token cache path with reference-codec execution, and the same state cap. Keep the published G7 pivots. A1 uses the 24 non-verdict p76 forced traces and FP32-state shadows to estimate per-head, per-width slopes after token 2,048 on the deployed PW recurrence. Use common head inputs for the width sweep, retain widths with trace-level LB95(D) ≤ 0.0423 per 1K tokens, use width 8 if none pass, and solve DB7's 2K Eq. 8 DP once. The sham uses the same DP and forces five width-2 heads with LB95(D) ≤ 0 to width 4, choosing the closest Eq. 8 marginal-cost matches. B1 starts at DB7 and replays complete plans on disjoint non-verdict forced prefixes against the bf16 teacher, using mean teacher-to-plan JS. For the bounded search, prelock up to three rounds of 24 distinct equal-byte paired width exchanges per round, proposed in increasing Eq. 8 cost, and move only to a replay winner. Use a fixed layer/head order for ties. Each exchange is priced by replaying the resulting complete plan. Freeze plans, byte ledgers, score rules, calibration and verdict manifests, and rival forecasts before opening any verdict rows.
Reference: DB7, clean 2K Eq. 8 per-head DP, scored 46.67% MATH versus published two-stage G7k3 at 22.92%, paired +23.75 ± 2.69 pp, E-0153 p2_pairs_oriented.csv row 201. DB7 scored 22.92% ZebraLogic on the separate E-0156 p3 panel. Faithful packed scores are pending.
Controls: A1 vs the five-head sham tests targeted growth screening against promotions of comparable Eq. 8 price. B1 vs DB7 tests selecting by complete-plan JS on the same feasible width menu and ledger against additive Eq. 8 selection. Also compare each remedy with DB7 and G7. For ordering, freeze the Eq. 8, A1 feasibility-then-Eq. 8, and B1 replay predictions on common scored pairs. Keep out-of-menu pairs, including G7 pivots where applicable, visible as coverage limits and report each score's coverage.
Units: E-0162 set A, 930 MATH items × 2 seeds and 546 ZebraLogic puzzles × 2 seeds, plus retrieval. G7, DB7 and two remedies, with the requested A1 sham as a fifth plan on the same units. Freeze the fresh subset from E-0162 results/data/sets162.json by stratified selection before scoring, and use seed IDs 162001 and 162002 for every answer-scored plan. MATH is drawn from A0-stopped strata. ZebraLogic set A includes forty grids with both dimensions 4–6. Report the A0 selection and the easy-grid mix, including the 26 puzzles in grid shapes with recorded room above DB7. Lock and freshness-check a common RULER-hard manifest before scoring it.; untouched, never read here: Unknown. No unread confirmation manifest is established by the records.
Precision: Use paired item averages over the two common seeds. E-0162 p1 gives SE = 100 × sqrt((v_between + v_within/2)/n) pp. The high proxy gives MATH 100 × sqrt((0.0360 + 0.2049/2)/930) = 1.22 pp for remedy vs remedy, with the archived remedy-vs-DB7 and remedy-vs-G7 proxies at 1.08 and 1.10 pp. The Zebra high proxy gives 100 × sqrt((0.0184 + 0.2715/2)/546) = 1.68 pp. For six prespecified contrasts per task, the planning critical value is 2.64, giving half-widths of 3.22 pp on high-proxy MATH and 4.43 pp on high-proxy Zebra. Thus the locked MATH panel can resolve a +4 pp difference with roughly Φ(4/1.22 − 2.64) = 0.74 power under that proxy. Use paired item-cluster intervals for the six contrasts A1−B1, A1−sham, each remedy−DB7 and each remedy−G7. Ordering and retrieval precision remain unprojected.
Budget: 64 GPU-h experiment cap and 6,998,368 B state ledger per arm. Correct the evidence block's Zebra estimate using E-0162 p1's recorded 0.00196 GPU-h per puzzle-seed-plan, which gives 546 × 2 × 4 × 0.00196 = 8.56 GPU-h for four arms. With the sham, MATH is 930 × 2 × 5 × 0.00133 = 12.37 GPU-h, Zebra is 546 × 2 × 5 × 0.00196 = 10.70, and retrieval is 0.96 × 5/7 = 0.69. Add A1's estimated 6, B1's estimated 8 and at most 1 GPU-h for reference-path feasibility checks, for about 38.8 GPU-h. The scoring costs are projections. Stage reference-path checks, calibration and locking, then common verdict batches in approximately four-hour wall-clock blocks, splitting either phase across blocks as needed and counting all attempts against 64 GPU-h.
Prediction: A1 at roughly 49.7% MATH and 25.9% ZebraLogic (A.md forecasts +3 ± 3 pp MATH and +3 ± 4 pp ZebraLogic added to the respective historical DB7 references) and B1 at 51 ± 8% MATH, 27 ± 11% ZebraLogic and 15 ± 7% ordering error (B.md extrapolation from E-0153/E-0155) vs DB7 at 46.67% MATH and 22.92% ZebraLogic on separate archived panels (E-0153 row 201 and E-0156 p3).
Contribution: new — A1 screens allowable widths by a bound on deployed scale-feedback growth before Eq. 8 allocation vs PACE's retained local rounding-energy rule and E-0157's detectable-positive-drift screen. B1 uses complete-plan replay to choose new equal-byte exchanges vs E-0155's replay ranking of a frozen candidate list and DB7's additive per-head allocation.; source: process/ideas/1219-1822-G_80-S1/select.md
Stop if: Use at most 1 GPU-h for reference-path feasibility checks on non-verdict inputs. Smoke each locked plan on one item. Stop before opening verdict rows if the reference path fails to reproduce the prescribed codec values through the real 128-token chunk-to-decode and PW queue transitions, including the 2-bit boundary and G7 pivots, if a plan exceeds the common ledger cap or a remedy coincides with its control, if freshness fails, or if projected cost exceeds 64 GPU-h. Score the scientific trial on the reference path as specified in process/plans/1219-1822-G_80/plan.md and CHARTER.md lines 94–95. Equal measured packed peak, packed codec-oracle equality and ≥6,000 generated tok/s per RTX PRO 6000 apply to deployment. E-0163 p2 records a packed mismatch and throughput of 4,562 tok/s for DB7 and 5,238 for G7.
Analysis: For 22/16, the recorded slope at width 2 has LB95 +1.43, above log(2)/16.384 = 0.0423, so A1 removes DB7's width-2 choice in that example. E-0157 used a zero-drift screen and iterative re-solving, changed 36 heads and never scored accuracy. B1's example changes the Eq. 8 order from HX0 over HX1017 (5.2413 < 5.3846) to HX1017 over HX0 by 0.000683. E-0155 reproduced that replay order on locked plans and did not test a new exchange-search winner. A2's stop-specific gradient and B2's prompt-conditional completion risk also remain eligible. The trial measures whether the two selected allocation changes improve fresh answer ordering and accuracy beyond their controls.
Derivation: none — the remedies' causes and equations are below and in process/ideas/1219-1822-G_80-S1
Feeds: not math — a scored trial of a method; a missed prediction goes back to its author
Grounding: process/ideas/1219-1822-G_80-S1/evidence.md
Already measured: process/ideas/1219-1822-G_80-S1/evidence.md, failed attempts
Advances: G-80 — test
Plan: the goal's final score of every arm on the same units, in this one call

Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.

Decision:
- A remedy gains at least +4 pp on MATH over its control and DB7 with simultaneous lower bounds above zero, lowers ordering error on resolved pairs, and shows no resolved Zebra or retrieval loss -> advance that locked remedy to confirmation after establishing an unread manifest.
- Both remedies meet that criterion -> advance one only if their direct MATH contrast resolves a useful advantage with consistent ordering and retrieval, otherwise retain both as supported and leave their relative rank open.
- The sham wins or matches A1 within a resolved useful-gain bound -> credit the promotion control and retire the claimed advantage of targeting growth. If A1's simultaneous upper bound over DB7 is below +2 pp and its capped-item contrast is nonpositive, apply A1's registered falsifier.
- DB7 wins or B1's simultaneous upper bound over DB7 is below +4 pp with no ordering improvement -> retain additive selection and retire B1's claimed advantage. If G7 leads on the matched verdict, carry G7 forward as the baseline.
- Ordering improves while accuracy fails the useful-gain test, or accuracy improves while ordering does not -> record the supported result only. A resolved retrieval loss blocks a G-80 advance.
- Intervals straddle the useful-gain decision, verdict ranks are unstable, or retrieval is too imprecise to establish the required comparison -> report too imprecise to tell for that outcome and leave the claim open.
- Reference-path qualification fails -> record the measured blocker and leave the remedies unscored.

## Remedy A1
- name: Growth-bounded DP
- cause: C1: the codec sets its scales from the quantized state, so at width 2 a few heads run away geometrically (22/16 D=+1.655 per 1K, norm 4.7e8; E-0157, E-0158). Eq. 8 linearises on a fixed trajectory and cannot see this
- objective: B_h={b: LB95(D_h(b)) <= ln2/16.384=0.0423}, D_h(b)=slope of ln(||S_hat_h||/||S_h_fp32||) per 1K tokens from token 2,048, 24 non-benchmark p76 traces, deployed PW path; min sum_h Eq8_h(b_h) s.t. sum bytes <= 6,998,368, b_h in B_h
- changed_choice: 1) measure D_h(b) for 768 heads x widths {2,3,4,6,8}; 2) drop the widths that fail the bound (fall back to 8 if none pass); 3) run DB7's Eq. 8 DP (2K calibration) on the allowed widths; 4) lock the plan
- incumbent_choice: DB7 (Eq. 8 DP): head 22/16 and four other high-drift heads at width 2
- example: head 22/16: D(2)=1.655, D(3)=1.115 > 0.0423 -> DB7 width 2, R1 width 4 (6 if D(4) fails); about +4,096 B per head, about 20.5 KB for 5 heads, freed from the heads with the lowest Eq. 8 cost per byte
- predicted: R1-DB7 MATH +3 +/- 3 pp, Zebra +3 +/- 4 pp (guess; upper reference P69HG7 +7.78 +/- 1.56, E-0153)
- rival_predicts: if C1 is wrong: R1-DB7 0 +/- 1.1 pp; DB7-G7 about +23.75 +/- 2.69 pp (archive)
- falsifier: simultaneous 95% upper bound of R1-DB7 < +2 pp on MATH and a capped-item contrast <= 0
- control: same DP but forcing 5 non-drifting width-2 heads (LB95 D <= 0, matched Eq. 8 marginal cost) to width 4
- nearest_method: PACE-4/8 promotes heads by linear retained error e/(1-a^2d); it cannot see nonlinear scale-feedback growth. E-0157 screened DP excludes every detectable drift (36 heads changed, never scored); R1 bounds growth over the 16K horizon
- cost: about 6 GPU-h drift table (guess), CPU DP; same codec and bytes; run time equal to DB7 (4,562 tok/s RC=0)

## Remedy B1
- name: Complete-plan interference search
- cause: Additive write costs omit downstream interaction; replay corrects 11/12 large live-score errors.
- objective: Minimize mean teacher-to-plan JS on forced prefixes under 6,998,368 B.
- changed_choice: Replay complete allocations and paired width exchanges jointly.
- incumbent_choice: Minimize additive Eq. 8 costs with GGA pivots.
- example: HX0 5.2413 versus HX1017 5.3846; replay favors HX1017 by 0.000683.
- predicted: MATH 51 ± 8%, Zebra 27 ± 11%, ordering error 15 ± 7%, E-0153/E-0155 extrapolation.
- rival_predicts: DB7 46 ± 7%, G7 23 ± 7% MATH.
- falsifier: No ordering improvement and simultaneous upper bound below +4 pp versus DB7.
- control: DB7 with the same feasible width menu.
- nearest_method: EvoPress uses output KL for compression search; this evaluates recurrent codec interactions.
- cost: Two engineering days, 8 GPU-h estimated, zero extra runtime bytes or operations.

Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a remedy cannot be built as written, stop and report it.
<!-- end of the fixed text -->

## Operations
Basis: retry exec_p1.PROMPT.md
Failed because: p1 checked that the inputs exist and ended after 50 s, judging the whole trial too large for one call (results/probes/p1.md); no GPU used, nothing built; changed: the operations are split by schedule into calls that run at the same time, this one does the plans, controls, manifests, forecasts and the lock only; building it is the work of the call.
Executor: sonnet.

**This call (p3) = the plans, controls, manifests, forecasts and the lock.** "It is large", "it is not built yet" or "the harness is missing" is no stop condition; only the `Stop if:` line of the fixed text is. Expect several hours: write code, run, check, repair, go on. Poll detached jobs in the foreground (each command at most 10 minutes) and do not end the call while your part is unfinished and can still progress. The fixed text above is the whole trial for context; the other parts belong to other calls: p2 builds and qualifies the scoring path on GPUs 0-3; a later call scores. Score no verdict item and read no accuracy in this call.
Work: (a) find the stored 2K Eq. 8 tables that E-0167 p1 used (its p1.md and code name them; they are in the repository or under experiments/E-0128 / E-0154) and reproduce DB7 768/768; take G7 from E-0159; (b) A1: the drift table D_h(b) with trace-level LB95 for 768 heads x {2,3,4,6,8} on the 24 p76 traces with the frozen codec under common head inputs (extend E-0166's rep166.py; its captures cover 12 traces, capture the other 12 with E-0165's cap165.py, streaming by layer or deleting each capture after use), then the DP once on the allowed widths; (c) A1's sham as the fixed text says; (d) B1: the bounded replay search, up to three rounds of 24 equal-byte exchanges, on non-verdict forced prefixes disjoint from A1's traces and from anything used to choose DB7, with the proposal list of every round written before its replay; run the replays in parallel over your GPUs; if projected cost passes 10 GPU-h, report the projection and reduce prefix count, not the rule, and say so; (e) the item manifests from sets162.json (freshness re-checked), seeds 162001 and 162002, the RULER-hard manifest, the forecast file (Eq. 8, A1 feasibility-then-Eq. 8, B1 replay orderings of the five plans), the analysis script with the six contrasts per task, byte ledgers; all under results/lock/ with sha256. If A1 equals DB7 or its sham, or B1's search finds no winner over DB7, write that plainly: it is a result and the fixed text says what follows.
Budget of this call: at most 15 GPU-h; use GPUs 4-7, and 0-3 when p2 leaves them idle (< 100 MiB). Disk: /SSD on gs15 is 92 % full (283 GB free): your part uses at most 60 GB; stream or delete your own intermediates, and delete nothing of others.
Report: results/probes/p3.md (English, answer first) and one section `## p3` in report.md (another call writes there too: append only, never rewrite). jobs.jsonl: append only.

**Where.** gs15 first: container aqrl_main through `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. GPUs 0-7, any that shows < 100 MiB right before the launch; use all free ones in parallel. New folder /SSD/actquant_rloop/E-0168 with copies of what you need; never edit another experiment's folder. Project folder: experiments/E-0168 (code/, results/). Slurm (RTXPro6000, QOS add_hpgpu, at most 4 queued, 4 CPU per GPU, no --time) only when more than 8 scoring jobs wait and the path runs there; say so if the vLLM environment is missing.

**Start from (read these first, adapt, do not rewrite):**
- Scoring path = reference-codec execution inside the serving engine, one path for every arm. Start from the E-0163 engine (experiments/E-0163/results/probes/p2.md: `E163_RC0=1`, serving command, batch sizes; experiments/E-0159 for the seven 7 MB plans, byte ledger and peak) and the frozen reference `code/ref163.py` (sha256 5accc9e8...). With RC=0 the packed kernels already equal the reference except one 2-bit code at the prompt-to-decode step (ZebraLogic item 30945, layer 5, step 11, head 19): the kernel multiplies by reciprocals where the reference divides (IEEE quotient). So switch the rounding arithmetic of the state codec to the reference's own (quotients, same order of operations; process/derivations/orc1/derivation.md lists the operations; experiments/E-0126 p2 measured such a kernel at about 1.9 x codec time). Speed is not a condition here, the projected total of 64 GPU-h is. Check on non-verdict inputs, in the engine's own batched path: prompt end, chunk-to-decode step, queue; widths 2, 3, 4, 6, 8; that recorded item; and G7's fp16 pivots, against the reference's values. Unequal values that are left: show each with both operands before deciding anything. Never the old decoded-state path (fq125): it recovers the state by a subtraction that loses precision (E-0161).
- Items, seeds, scorers, rates: experiments/E-0162/results/probes/p1.md, results/data/sets162.json (math_A, zebra_A); prompts and scorers as in experiments/E-0156/code (prep156.py, ana156.py). RULER-hard items as in E-0132.
- Plans: DB7 = P52DB7, G7 = G7k3 (experiments/E-0159, E-0163); DP over stored 2K Eq. 8 tables that reproduces DB7 768/768: experiments/E-0167/code. Anything a remedy needs that is not here: compute it as the remedy text says.
- Drift of the state norm per head on the deployed path: experiments/E-0157/code (h157c.py, strided128_p157.py, screen157.py; the p76 traces c24_traces.json), experiments/E-0166/code/rep166.py (common-control replay of selected heads x widths 2-8 with the frozen codec; captures of 12 traces in /SSD/actquant_rloop/E-0166/cap). E-0157 used the earlier harness: use the frozen codec for the table you lock.
- Whole-plan replay: experiments/E-0155/code and experiments/E-0165/code/wpana165.py (matched teacher for the batch size in use).

**Order.** (1) Build every plan and its control on non-benchmark inputs; write the plans, byte ledgers, calibration and item manifests, seeds, forecasts and analysis code to results/lock/ with sha256 before any verdict item is generated. (2) Smoke each plan on one item that is not in the verdict set. (3) Score in the order the trial text gives, the same items and seeds for every arm, interleaved over GPUs so that no arm sits on one GPU. (4) Read no accuracy of a remedy before all arms of the common batch are complete.

**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. Never shorten a generation. Delete nothing you did not create. Mirror submitted / eta / end lines to experiments/E-0168/jobs.jsonl in the repository. Do not commit.
**Report.** results/probes/p3.md (English, answer first) and a section in report.md. State measured GPU-h and peak memory per arm, tok/s as a separate deployment figure, and every deviation from the text above.

---
# Executor: implement and run E-0168

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0168/report.md`, so
everything else goes to files. Run every command from the project root.

**You run as one non-interactive turn.** When you end, your process exits and nothing re-invokes you: a background
task, poller or monitor you start to "notify you later" is never read (background Bash calls are refused). Every
result you need in this call is waited for in the foreground (a sleep loop, each command <= 10 minutes, up to ~20
minutes in all); anything longer is a detached job (rules 5-7) handed over in report.md (status, run ids), then you
end.

**Every turn re-reads the whole call, so turns are the cost** (12-19: 63 a call, nearly all one command each, a fifth of
them waits). Send independent reads, checks and edits as parallel tool calls of one message; put steps that follow each
other into one script that stops at the first failure and prints a short summary (counts, the failing line and the log's
path; the full output stays on disk). Wait with one blocking loop on the end marker, never with repeated looks at a log.
When all that is left is waiting for a detached job, hand it over and end; watch.py wakes the PI.

**Start from the brief.** Begin at its "Start from" block (the code, command and files it names) and open other files
only when a named dependency needs them; an item marked "unknown" is yours to find.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

**Probe call** (the call id is `pN`; there is no lock and no full run): rules 1 and 8-12 (report.md, smoke, launcher,
finalize, `ready`, the prereg's units and budget) do not apply, and what other rules write to report.md (a blocked
status, the Cleanup list) goes into `results/probes/pN.md`; stay within the brief's development units, resources and
cap, with the least code. Write `results/probes/pN.md`: what was measured, the numbers, how, and a "Cleanup" list as
in rule 16. Never run evaluation units.
- **Family harness.** Probes of one family (the same generation / scoring path; other arms, variants, data sets or
  units) call one shared harness that takes those as arguments: the one the brief's "Start from" names, else
  `experiments/<E>/code/harness/` you write now as that harness (arguments, not copies per probe), smoke once with a
  known-answer check, and tag with a version in `pN.md`. Its smoke starts with a preflight: paths and mounts exist,
  imports load, every input an arm swaps in is complete, each step fits in memory, every expected arm is configured,
  and the scorer reads the smoke outputs. Later probes pass arguments; a change to the harness is a new version with
  its own smoke. Never a new per-probe generation script when a harness covers the arms. A rerun skips arms whose
  outputs exist and validate for the same configuration; per-unit results and builds the family reuses stay (list
  them under Cleanup as kept).
- **Setup check before any grid** (probes and runs). One smoke shows, before any grid or full run: the measured path
  is the path being judged (list each step of the deployed or reference path and the harness's step, name every
  difference); the reference scored against itself gives zero; a no-op arm (cast or copy only) gives about zero; the
  effect being measured is above twice its standard error on a few units; the grid's wall clock on the given lanes.
  The same smoke also checks the inputs (12-18: a confounded comparison, a lost checkpoint, a drifted control and
  off-grid units each voided a result): each input and control by exact identity (path plus size and mtime or a hash,
  data split, unit list, config), each unit eligible under the brief's rules, and each control reproducing its earlier
  run within the brief's tolerance when the brief names one; and the files the brief's follow-ups or audit will need are
  written. Record them under "Inputs" in the smoke file (or `pN.md`).
  A failed check ends the call there with `status: failed` and the check's numbers; never launch the grid anyway.
  The brief's `Stop if:` is applied the same way between its stages.
- **Screen, then the full run.** Before generating on all units, run every arm on a small slice (32 units by default,
  the real generation cap) and check its outputs: share that hit the cap, loops / repetition, empty or constant
  outputs. An arm whose screen is degenerate (most outputs at the cap or looping) is reported with its screen numbers
  and not run in full, unless the brief says that behavior is what is measured.
- **Throughput** (probes and runs). Evaluate units in batches (padded and masked, the same batch shape for the
  reference and every arm), never one unit or one chunk at a time; when an arm changes one part, recompute only from
  that part on and reuse the cached rest; shard independent arms or unit slices over every lane the brief gives. The
  smoke measures units per second, GPU use and peak memory per lane and gives the full run's ETA on the given lanes in
  smoke.md; a run on one lane far below its memory or compute is fixed before the full run. `pN.md` / report.md state
  units/s, GPU use and wall time per arm. Models and data are read from, and downloaded to, the brief's `Assets` /
  `Download` places only.
Brief kinds:
- a **prepare-only** brief ("prepare only; no launch"): write and smoke the code, put the exact launch command(s),
  GPUs needed and expected time under "Launch" in `results/probes/pN.md`, start nothing on GPUs beyond the smoke, and
  end it `status: prepared`;
- a **prepare-and-launch** brief ("prepare, then launch on <lanes>"): the same, then, when its smoke passed and those
  lanes are free (check them first), start the run there yourself (jobs.jsonl lines as rules 5-7), say so under
  "Launch", and end it `status: launched` with the run ids; a lane in use -> as prepare-only;
- a **fact probe** names its facts (a count, a dtype, a cost) and the follow-up for each possible answer: measure
  each, and its follow-up when the answer calls for it; report no result on the question;
- a **First test** names a contrast with its control arms: run exactly those arms on the named development units and
  report each arm's numbers per unit and level, and every comparison you made and the units you looked at; the PI
  applies the brief's go / retire / in-between rule.
End `pN.md` with its status: `prepared` or `launched` (above), `probed` when the numbers are in, or `failed` and why.

## Files and edits
1. **First**, if `experiments/E-0168/report.md` does not exist, copy `templates/report.md` there (`status: running`); if it
   exists (a later call), continue it. Update it at every milestone: a turn or budget limit can end you at any point,
   and the report on disk is all the PI gets.
2. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
3. Write only inside `experiments/E-0168/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project code
   to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
   Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run it
   once. Send long output to files under `results/` and read only the parts you need.
4. A launched job runs from files nobody edits while it runs: a repair goes into new files (a new script or a copied
   code dir) used only by jobs launched after it; never edit a script, config or queue a running job reads (an in-run
   edit corrupts the running job).

## Jobs
5. **Before launching any job**, append its line to `experiments/E-0168/jobs.jsonl` (templates/jobs.example.jsonl):
   - run_id (`E-0168-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number), gpu_ids,
     gpu_type, log, cmd, code_rev, status "running", `"host"` (`hostname -s` of the machine the pid lives on: an ssh
     run's server; for a Slurm job, the machine you submit from), and `eta`: the local time its result is expected
     (`"2026-12-14T21:30"`, from the smoke's time per unit, the queue wait and the finalize step);
   - a shared artifact a comparison depends on (a built model, index, cache) is built once; each launch line that uses
     it carries `artifact_digest` and `build_host_type`, checked before use; stop on an unexpected digest change. A
     rebuild on another machine type is a separate preregistered arm (a planned build-variation test names each build);
   - a rerun of a failed run (its line has `"supersedes"`) also carries `"failed_because": "<the cause and its evidence file | unknown: <what was
     checked>>"` and `"changed": "<what differs now>"`; with nothing changed, only a fault outside the run (a lost node, a
     full disk) is rerun as it was, once;
   - then launch, then append `{"run_id": ..., "event": "submitted", "job_id": ...}` (`job_id` for a Slurm job, `"pid"`
     for a process on a server or here). Never edit a line: the job may be writing its end line at the same moment;
   - when the expected time changes (queue wait, a slower rate in the log), append `{"run_id": ..., "event": "eta",
     "eta": ..., "why": ...}`; the last eta counts.
6. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle; before starting on one, check with `watch.py --lanes`
   that it is ours and idle. When the last run you planned on an assigned GPU (or shared slot) in this call has ended,
   release it at once, before your analysis: append `{"exp": "E-0168", "event": "release", "lanes": "<host:gpu, ...>",
   "call": "<this call id>", "at": "<local ISO time>"}` to experiments/E-0168/jobs.jsonl; never use a released GPU again
   in this call. A chain of stages picks each stage's GPUs when that stage starts, from the brief's lanes free then
   (nvidia-smi on its server), never from a list fixed at launch; it waits for an earlier step by its end file or done
   marker, never by `kill -0 <pid>` (true for a zombie: a container's PID 1 may not reap it); its launch line names
   them as `"after": ["<run_id>", ...]`, so its quiet log is not taken for a stall while they run.
7. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0168/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A local job starts detached with
   `source scripts/kit.sh; spawn <log> <log> bash -c '<the line above, without its redirection>'` (its own session;
   the printed pid goes into the `submitted` line), never `nohup ... &`: a job in your Bash call's process group is
   killed when the call or your turn ends early, with an empty log (the guard refuses it). Each job gets its own new log, never one an earlier job wrote. Where the brief's `Job scratch:` line names one (a disk
   local to the compute node), a queued job writes its scheduler output, logs, outputs and caches there, never
   repeatedly to the project's network disk; on exit (a `trap ... EXIT`, so a failure copies too) it copies the log
   and only the results the prereg needs to `experiments/E-0168/results/`, removes its scratch folder, and still appends
   its end line to jobs.jsonl as above (the launch line's `log` names the copied log). A job on a server that cannot see the project folder
   leaves only the log stamps: its launch line names `"end_file": "<abs path of that log on the server>"` (one file
   per run, never a glob), which watch.py reads to write the end line.

## Smoke, then hand over
8. **Smoke first.** Write `code/launch.sh` and `code/finalize.sh` (rule 9) first, then run the smoke from its own
   `code/smoke.sh` (never through launch.sh, which the kit guard refuses before the lock and the launch check), as one
   foreground command that runs the sanity case, the production-scored units and the decision cases and saves every
   output. On failure report the first failed step, expected vs actual, exit code and evidence path. It covers:
   - **Manifest**: `results/smoke/manifest.md`: for each registered quantity and win / kill row, the file:line of the
     function that computes it, the scorer, units, split and the smoke rows that carry it; the launch commands and the
     loaded configuration files. The launch check and the audit start from it.
   - **Sanity test**: expected value, actual value and tolerance in `results/smoke/smoke.md`.
   - **Production scorer**: 1-2 units through it, writing to `results/smoke/` (never mixed with the full run's files):
     `results/smoke/per_unit.jsonl` (one line per unit and arm: {"metric", "group", "unit", "value"}, plus "split"
     when the prereg splits units, plus `"by": {factor: level}` for every factor in the prereg's `Breakdown` line,
     plus `"ran_on"` when the prereg's `Runs on` names a target: the value the runtime reports at run time, never the
     configured one) and `results/smoke/metrics.json`. Check it with `python scripts/score.py experiments/E-0168
     --results results/smoke`: every win / kill row must show a value and no `problems`.
   - **Reference match**: for every distinct arm, one unit through the unmodified released implementation (or the
     suite's reference path) on the same backend next to ours; record for both: token ids of the rendered input,
     model revision, dtype / precision, stored bytes per value against the budget, scorer output, and the runtime that
     served it. A mismatch is fixed before the full run.
   - **Known-answer contrast**: one case where the arms' values differ by a known amount, and the registered
     difference computed from it (its sign and size as the prereg's formula predicts).
   - **Decision cases**: the review's round-1 counterexample cases through the same finalize.sh and score.py that
     authorize the full-run action, including a missing or partial arm where it changes the action; expected and
     actual decisions.
   Record the outputs and the code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, run inside
   `experiments/E-0168`) in `results/smoke/smoke.md` (the auditor reads it) and in report.md. No full run before this
   passes on the current code; change the code afterwards and you smoke again.
   Waiting: a smoke job that waits in a queue for more than a few minutes or will not finish within ~20 minutes is not
   waited for: set report.md `status: smoke_pending` with its run id and end. One that will end sooner is waited for in
   the foreground with one blocking loop (`while ! grep -q '^EXIT' <log>; do sleep 60; done` under `timeout 600`,
   repeated), never with repeated short looks at the same log (each look is a paid turn); then read only the end lines
   and the smoke files.
9. **Hand over for the pre-launch check, then stop.** `code/launch.sh` launches exactly the registered arms / seeds /
   shards, never more, as separate detached jobs with their jobs.jsonl lines (rules 5-7); `code/finalize.sh` turns the
   raw outputs into the complete per_unit.jsonl and, when it succeeds, writes `results/finalize.done` listing the run
   ids it used. Check that both are the smoked versions (the code hash in smoke.md), set report.md `status: ready` with
   the code hash, and end. The PI has the code checked against the prereg and launches it (or starts a fix round). A
   brief that says "launch after the check passed" means: run `bash experiments/E-0168/code/launch.sh` as it is, check
   each job started, set `status: running` with the run ids, and end.

## Results
10. Use the prereg's units, arms, seeds and budget exactly. Facts only; no interpretation.
11. Record per unit and arm what the prereg's `Recorded` line names (the generated output, its token count, the
    signals such as logits / margins / probabilities) in `results/outputs.jsonl` (large arrays as files it points to).
    In report.md "Breakdown and outputs": score.py's per-level table, the failure types you counted in the outputs,
    and 2-3 real examples per arm (a win, a loss), quoted, with their signals.
12. In report.md "Calls", add one line for this call: date, what you did, every file you changed.

## Machine
13. Large artifacts (checkpoints > 1 GB) never under the project root: use the asset folder named in the site rules.
14. **Never sit stuck.** A command that can run longer than ~10 minutes is a detached job (rules 5-7), never a
    foreground wait. A command that hangs, or a problem you cannot fix within this brief (a dead job, a missing file,
    permission or package, a GPU you cannot get, the same error twice): stop what you started by its exact pid, write
    report.md `status: blocked` (or `failed`) with the failing step, the last lines of evidence and what would unblock
    it, and end. Ending is how the PI learns of it; waiting, polling or retrying the same thing is not.
15. **Background helpers and heavy work.** A helper that must outlive your turn (a watch loop, queue driver, poller,
    sync) starts only with `source scripts/kit.sh; bg <E> <name> <hours> <cmd...>` (a time limit it cannot pass); its
    remote checks reuse one ssh connection per server (ControlMaster; never a new multi-hop login per poll); every
    other background process you start ends before your call ends. Heavy CPU, memory or disk work (long analyses,
    whole test suites, parallel tests or builds, scans of large folders, model or dataset downloads, mass deletes, loading a model) runs where the site notes say (a
    compute node or the GPU server; a `- CPU jobs:` line in process/sites.md says how), not on the machine you run on: it
    is shared, each user's cores and memory there may be capped, and on a login node only serial checks of about 10 s run. Stop a process by its exact pid, never by pattern (`pkill -f`, `killall`).
16. **Clean up before you end** (every call, whatever its status): delete what you created that nothing will read
    again: temporary files and folders, caches and environments you made for this call, scratch outputs, smoke
    leftovers the report does not cite, copies of code or data on other servers, downloaded files only this call used,
    background processes no longer needed. Keep everything the audit and the report need (code/, results/ incl.
    smoke.md, per_unit.jsonl, outputs.jsonl, logs, jobs.jsonl) and anything a still-running job uses. Never delete what
    you did not create or what another experiment or session uses, or what `process/keep.jsonl` holds (a file a later
    step needs: the brief's "Keep" line adds it there). List in report.md "Cleanup" what you deleted (paths, size) and
    what you left on purpose (with why).

Your final message: one line (the status and the report path).
