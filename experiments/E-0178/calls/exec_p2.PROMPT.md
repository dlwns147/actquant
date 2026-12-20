# Trial of process/ideas/1220-1342-G_80-S1 (fixed text, written by scripts/idea.py from the selection: never edit it)

Basis: selection process/ideas/1220-1342-G_80-S1
Method: selected process/ideas/1220-1342-G_80-S1
Plan step: 1220-1342-G_80 S1
Question: Under actual quad/PW, does either width price improve prospective equal-byte exchange ordering and produce a frozen allocation that beats HX1017 and its matched control on generated accuracy?
Goal metric: Generated MATH and ZebraLogic accuracy, reported separately, with a 16,384-token cap, two common seeds, and capped generations scored zero. Accuracy is the verdict only. Held-out exchange ordering is a separate model check.; useful margin S1 numeric margin unknown. Prior rounding lock: +2.5 pp MATH with positive paired evidence and no resolved ZebraLogic loss. S1 bar: improve held-out exchange ordering and beat HX1017+quad on paired accuracy with identical quad/PW. experiments/E-0173/results/lock/LOCK173.json, pk_check/goal.md, process/consults/1220-1345/answer.md. Use 2.5 pp to size this trial.
Contrast: One call with eight roles: HX1017, published G7, native Eq. 8 DP DB7, R6, B1 endpoint-growth DP, B1 flat-read DP, B2 boundary-exposure DP, and B2 unit-sensitivity DP. Match Qwen3.5-4B, AWQ W4, K3 KIVI g128, actual quad/PW-S8, real 128-token chunked cache path, measured state bytes including applicable metadata, and all generation and scoring settings. Share the per-head width menu and DP tie rules across each remedy/control pair. B1 averages traces equally and applies its clipped endpoint extrapolation to uninterrupted width-specific replay at the specified stride-32 reads. B2 uses the specified fixed-prefix suffix probes at stride 32 and multiplies each head's independently measured projected error by the sensitivity of the layer output; it estimates that sensitivity from residual perturbations rather than joint state-head width changes. Freeze derivations, assumptions, compute costs, reductions against GGA/PACE/STEP, forecasts, exchange directions, and all allocations before opening their held-out evidence. Check B1's L17 H16→H27 exchange and B2's L22 H12→H16 exchange under actual quad/PW against Eq. 8 on held-out replay. Also freeze a byte-neutral cross-layer B2 exchange that distinguishes the sensitivity-weighted price from unit sensitivity, since both heads in the submitted L22 example share the same multiplier. Deduplicate identical allocations for scoring and report their exact ties.
Reference: HX1017 + quad/PW, 77.80% MATH and 85.90% ZebraLogic on the historical development panel (experiments/E-0173/results/probes/p4.md, evidence.md:29). Rerun it on the locked common subset.
Controls: B1 uses the uniform mean of the same sixteen projected-error reads, isolating the endpoint extrapolation. B2 sets every layer sensitivity to one with the same per-head projected errors, isolating the boundary weighting. Keep both controls because the proposals do not establish that the two underlying error averages are identical. DB7 supplies the Eq. 8 exchange comparator.
Units: Scored development: 930 MATH + 546 ZebraLogic × two seed streams, 162001/162002. Selector development: 512 DeepScaleR prompts × two streams. Exact untouched S1 replay units unknown. experiments/E-0169/results/probes/p5.md, experiments/E-0172/results/probes/p1.md. For this call, lock 829 of the 930 MATH items in a fixed stratified order and all 546 ZebraLogic items, with both original seed streams and original item-index mapping. Audit and lock a disjoint nonbenchmark replay split before fitting or inspecting exchange results.; untouched, never read here: E-0172: 441 A0 length-screened MATH + 546 ZebraLogic; zero recorded overlaps and no benchmark verdict in E-0172. Literal unread status unknown. experiments/E-0172/report.md, experiments/E-0172/results/lock/freshness172.json. Audit identities and keep these units reserved for subsequent confirmation.
Precision: Average the two paired seed differences within item and bootstrap paired items within task, preserving MATH length strata. Using the higher historical MATH SE of 1.18 pp at 930 items, the smallest integer n with 2 × 1.18 × sqrt(930/n) ≤ 2.5 is 829. This projects 1.20–1.25 pp MATH SE and 1.12–1.37 pp ZebraLogic SE with all 546 puzzles (evidence.md:121). The ZebraLogic panel therefore resolves roughly 2.24–2.74 pp at two SEs, and smaller losses can remain unresolved. Report observed paired SEs and intervals for remedy–incumbent and remedy–control contrasts. The historical figures size the trial and the measured intervals govern its verdict.
Budget: 6,998,368 B inclusive of applicable state metadata; 64 GPU-h per-experiment cap; dedicated S1 GPU-h and paired SE unknown. Historical constant-variance extrapolation 1.64–1.71 pp MATH and 1.12–1.37 pp ZebraLogic. pk_check/goal.md, pk_check/CHARTER.md, process/readings/E-0169-p5/reading.md, experiments/E-0173/results/probes/p4.md. For the development slice, estimate scoring at 2 × (829 + 546) × 0.00090 × (3304/2456) ≈ 3.33 GPU-h per arm, using the chunk-path row estimate in experiments/E-0169/results/probes/p4.md:39 and the recorded nearest-to-quad timing ratio in evidence.md:33. Eight arms cost about 26.7 GPU-h. Add up to 10 for B1 replay, 15 for B2 suffix probes with shared replay, and 1 for feasibility, about 52.7 total with 11.3 for independent replay checks and timing variation. Reproject from the smoke. Stage calibration, exchange replay, and paired scoring in about four-hour wall-clock tranches, keeping common item/seed blocks across arms.
Prediction: B1 79.3 ± 4% MATH / 86.5 ± 4% ZebraLogic (B.md:8); B2 78.3 ± 5% / 88.1 ± 5% (B.md:22) vs HX1017 + quad/PW at the historical 77.80% / 85.90% (evidence.md:29).
Contribution: new — Extrapolated full projected-error growth and finite token-boundary sensitivity independently reprice equal-byte head exchanges vs native GGA Eq. 8 DP (DB7), with flat-read and unit-sensitivity controls and HX1017 as the live accuracy bar.; source: process/ideas/1220-1342-G_80-S1/select.md
Stop if: Use at most 1 GPU-h to smoke one non-verdict item per scoring path, time representative replay and suffix probes, and qualify the independent finite-precision codec oracle. Stop before benchmark scoring if the audit cannot establish the specified equal-byte execution for all roles with their frozen widths, if oracle qualification fails, if manifest or seed integrity fails, or if the measured work projection exceeds 64 GPU-h for the locked comparison. Record a failed exchange prediction as a model-check result and carry technically qualified frozen allocations through to generated accuracy.
Analysis: B1's extrapolation changes the relative price when readout error growth differs by head. B2's multiplier can reorder cross-layer moves, while it preserves the unit-sensitivity ordering within L22 for positive sensitivity. The prior retained-direction exchange had −31 × 10^-6 whole-plan replay gain with bounds [−70,+7] × 10^-6 (evidence.md:81). The unknown is whether either proposed price predicts distinct exchanges under actual quad/PW and whether those choices improve generated accuracy beyond the incumbent and its own control.
Derivation: none — the remedies' causes and equations are below and in process/ideas/1220-1342-G_80-S1
Already measured: process/ideas/1220-1342-G_80-S1/evidence.md, failed attempts
Plan: the goal's final score of every arm on the same units, in this one call

Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.

Decision:
- One remedy improves held-out exchange ordering, has a positive paired MATH lower 95% bound versus both HX1017 and its control, reaches the recorded 2.5 pp planning benchmark versus HX1017, and shows no resolved ZebraLogic loss -> advance that frozen model to reserved confirmation.
- Both remedies meet those conditions -> report both and use their direct paired accuracy contrast to identify any resolved lead. Carry both forward if that contrast is unresolved.
- A control wins or ties its remedy by identical allocation -> attribute no incremental gain to the added pricing term. If a control beats HX1017, report its independently observed allocation gain.
- G7, DB7, or R6 beats HX1017 on the locked panel -> treat the strongest resolved comparator as the live bar before advancing a model.
- A remedy improves replay ordering alone or wins on accuracy while failing the exchange prediction -> report the observed gain on its own measure and leave the width-price explanation unvalidated.
- The paired intervals admit both no gain and a useful gain at the end of the run -> record too imprecise to tell and retain HX1017 as the observed incumbent pending confirmation.
- Neither remedy clears the bar and the paired intervals rule out a useful gain -> close the trial without advancing either remedy.

## Remedy B1
- name: Projected error growth
- cause: Repeated rounding accumulates readout damage. E-0170 quad/nearest error ratios fall from approximately 1.03 to 0.70 between writes 63 and 511.
- objective: Let E and L be mean squared projected readout errors at lags 32–128 and 160–512. Minimize the DP sum of max(0,L+176*(L-E)/256), averaging traces equally.
- changed_choice: Replay uninterrupted width-specific histories. At every 512-write block measure all sixteen stride-32 errors, with no direction filter. Compute E and L, then allocate by the extrapolated endpoint.
- incumbent_choice: HX1017 gives L17 H16 three bits and H27 two. Eq. 8 opposes exchanging them.
- example: E-0165 held-out fork-MSE band gains -0.0023 and +0.0062 imply +0.0120 endpoint gain. Exchange H16 and H27 at zero byte difference. Predict the sign survives unfiltered quad replay.
- predicted: 79.3 ± 4 MATH / 86.5 ± 4 ZebraLogic. Assume recovery of roughly 12 percent of the historical 12.58 / 5.22 pp completion contrast.
- rival_predicts: HX1017 77.8 / 85.9. Flat projected-MSE control and failed mechanism approximately 76 / 84 ± 6 pp.
- falsifier: Retire if frozen exchanges fail to improve held-out endpoint error over Eq. 8 exchanges, or the locked allocation loses resolved accuracy to HX1017.
- control: Uniform mean projected error over the same sixteen reads.
- nearest_method: STEPQuant lifetime allocation and E-0165 K4. Measure temporal growth of full projected error without lifetime weights or retained-direction filtering.
- cost: Adapt E-0165 replay, estimated two engineering days and 6–10 GPU-h calibration. No new runtime operations or bytes. HX1017 quad measured 2456 tok/s, new speed unknown.

## Remedy B2
- name: Decision-boundary exposure
- cause: Finite residual perturbations disrupt answer production. Eight of nine examined finished ZebraLogic failures were unparsed.
- objective: For layer l estimate S_l as mean inverse squared token-flip radius. Price head h at width b by S_l times its mean squared projected readout error. Assume locally planar boundaries and isotropic disturbances.
- changed_choice: At every 32nd calibration token inject a unit Gaussian direction normalized to length one after the layer output. Double radius from the teacher residual RMS until the common-randomness sampled token changes, then bisect eight times. Stop at twice residual norm and assign zero sensitivity to uncrossed directions. Replay only the remaining layers for that token with fixed prefix caches. Average over tokens, then solve DP.
- incumbent_choice: HX1017 retains L22 H12 at three bits and H16 at two.
- example: E-0165 discovery exchange L22 H12 to two and H16 to three costs Eq. 8 +0.14039 but saves 50.9353 times positive S_22 in this price. Same bytes.
- predicted: 78.3 ± 5 MATH / 88.1 ± 5 ZebraLogic. Assume one quarter recovery of the estimated 8.87 pp answer-production gap on ZebraLogic and little MATH gain.
- rival_predicts: HX1017 77.8 / 85.9. Constant-sensitivity control and failed mechanism approximately 76 / 84 ± 6 pp.
- falsifier: Retire if measured layer sensitivity fails to improve held-out token-flip ordering over constant sensitivity, or locked accuracy loses to HX1017.
- control: Set every layer sensitivity to one, retaining identical quad replay.
- nearest_method: Counterfactual-Faithful Quantization, arXiv 2605.17160, preserves teacher decisions at recourse points. Here finite token-boundary radii price recurrent head widths without training.
- cost: Estimated three engineering days, shared replay plus 8–15 GPU-h batched suffix probes. Smoke and project before proceeding. Budget 30 GPU-h for shared verdicts, total target below 64 GPU-h. No runtime operations or extra storage. Speed requires measurement.

Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a remedy cannot be built as written, stop and report it.
<!-- end of the fixed text -->

## Operations
Preflight: first stage — one unit of every arm through the whole path to the final score, on the machine and environment of the run; deployment conditions do not stop it
Plan step: 1220-1342-G_80 S1
Resources: slurm 4; writes 40 GB to /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0178, free 49 GB (quota -s: user quota 1,951 of 2,000 GB; large replay files go to gs15 /SSD when its GPUs free up); gpu_h 48 of 64
Preflight: first stage — the trial's own <=1 GPU-h smoke (one non-verdict item per scoring path, replay + suffix-probe timing, codec oracle) before any calibration run

**Where.** Slurm `-p RTXPro6000 -q normal` (bitwise equal to gs15; tf5 image via experiments/E-0098/code/slurm98.sbatch; no --time; up to 4 jobs); gs15 GPUs 1-7 belong to E-0177, GPU 0 to E-0175 until their release lines; take gs15 GPUs only after a release line. Copy code from E-0165 / E-0170 / E-0173 / E-0176 (never edit their folders); E-0176 code/queue176.sh + chain pattern; E-0172 fresh manifests and seeds for scoring.
**Facts from E-0176 (scored 14:04):** state error explains 0.95 [0.78, 1.14] (MATH) / 0.91 [0.82, 0.99] (Zebra) of the DB7/K3 cap gap over fp32/bf16; KV effects unresolved (MDE 3-8 pp); caps are open-thinking; price state error only.
**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; kill only exact PIDs you started. Never shorten a generation (16,384 tokens). No RULER (user G-99). Commit nothing. Record every run in jobs.jsonl with gpu_ids and eta.
Basis: retry exec_p1.PROMPT.md
Failed because: not a failure — p1 ran only the HX1017+quad smoke (1 MATH item, scored, 0.06 GPU-h) and stopped: the B1 and B2 allocation code does not exist, R6's plan file was not found, replay / suffix-probe timing and the codec oracle were not run (results/probes/p1.md); changed: this call builds them: (1) B1: uninterrupted width-specific quad/PW replay on calibration traces (copy E-0165 replay), sixteen stride-32 projected readout errors per 512-write block, E/L and the clipped endpoint price, flat-read control; (2) B2: fixed-prefix suffix probes at stride 32, per-layer S_l by radius bisection, unit-sensitivity control; (3) R6 plan from E-0172 (experiments/E-0172/results/lock/plans or /SSD/actquant_rloop/E-0172/plans); (4) time replay and probes on 1 GPU, reproject GPU-h; (5) the codec oracle; then DP allocations for the four remedy/control arms, frozen with the exchanges, before any scoring. Use gs15 GPUs as they are released (E-0177 / E-0175 release lines) or Slurm; work in stages, each stage writes its outputs and a Continue block so a later call resumes

---
# Probe executor: run E-0178 probe

You run one development probe (no prereg lock, no full run, no `report.md`), write `experiments/E-0178/results/probes/pN.md`, and stop. Run every command from the project root. Never run held-out evaluation units.

**One non-interactive turn.** When you end, your process exits: background Bash tasks or pollers are refused. Wait in the foreground only up to ~20 min total (each sleep loop <= 10 min, one blocking wait on the end marker); anything longer is a detached job (`spawn`) handed over in `pN.md` with its run id, then end.

**Batch to save turns.** Send independent reads/checks/edits in one message; chain dependent steps in one script that stops on first failure and prints counts, failing line and log path.

**Start from the brief.** Begin at its "Start from" block; open other files only when a named dependency needs them. Write only inside `experiments/E-0178/` (`code/`, `results/`, `jobs.jsonl`) unless the brief names project code; never edit the kit (`PROCESS.md`, `prompts/`, `scripts/`, `hooks/`). Never edit a file a running job reads.

**Analysis rule.** Never judge by average alone. Break metrics down by task, model, setting and constraint, and inspect real outputs (tokens, lengths, failure types, examples) and model signals (logits, margins) where available.

**Harness, setup check and screen.**
- Reuse the family harness (`Start from` or `experiments/E-0178/code/harness/`) with arguments; tag its version in `pN.md`. Skip arms whose outputs already validate for the same config.
- **Preflight first** (the brief's `Preflight:` line): one unit through every stage to the final number, in the environment and on the kind of machine the run will use, before you prepare or launch anything large, with the launch's own command and configuration (only fewer units). Then multiply its measured size and time by the whole run and compare: peak storage with the free space now (the brief's `Resources:` command), GPU-hours with `python3 scripts/budget.py E-0178 --plan <GPU-h> --cap <cap>` (exit 1 = over), again before every later launch; what does not fit is not started (`status: prepared`, with the numbers). It fails -> fix what is yours to fix and try once more; else stop, `status: failed`, with the cause. Never end after only reading and checking inputs: do the first stage.
- Before any grid: run one smoke that checks paths/imports/inputs/memory, reference-vs-self = 0, no-op arm ~ 0, signal > 2 SE on a few units, exact input/control identities (path, size, mtime/hash, split), and wall-clock ETA. Record under `Inputs` in `pN.md`. On any failure, stop with `status: failed` and do not launch the grid. Apply `Stop if:` the same way between stages.
- Screen every arm on a small slice (32 units default) before running all dev units; stop degenerate arms (mostly capped/looping) unless measuring that behavior.
- Batch evaluations (same padded batch shape across arms), cache shared prefixes, and shard across assigned lanes. Report units/s, GPU use and wall time per arm. Read/download models and data only in the brief's `Assets` / `Download` paths.

**Brief kinds:**
- **prepare-only**: write and smoke code, record exact launch commands/GPUs/ETA under `Launch` in `pN.md`, `status: prepared`.
- **prepare-and-launch**: same, then launch on free assigned lanes (`jobs.jsonl` below), `status: launched` (or `prepared` if busy).
- **fact probe / First test / trial**: run the exact arms and controls on the named dev units; report per-unit/level numbers, paired differences with SEs, and every comparison made; end `pN.md` with `status: probed` (or `failed` and why).

**Jobs (`experiments/E-0178/jobs.jsonl`):**
1. Before launching, append a line with `run_id` (`E-0178-pN-<what>`), `launched` (local ISO time), `where`, `gpus`, `gpu_ids`, `gpu_type`, `log`, `cmd`, `code_rev`, `status: "running"`, `host` (`hostname -s`), `eta` (local ISO time), plus `artifact_digest`/`build_host_type` for shared artifacts and `supersedes`/`failed_because`/`changed` for reruns. Then launch, then append `{"run_id": ..., "event": "submitted", "job_id": ...}` (or `"pid"`). Never edit existing lines; update ETA with `{"run_id": ..., "event": "eta", "eta": ..., "why": ...}`.
2. Use only the GPUs assigned in the brief (`CUDA_VISIBLE_DEVICES`) or SLURM. Check `watch.py --lanes` first. Release GPUs as soon as your last run on them ends by appending `{"exp": "E-0178", "event": "release", "lanes": "...", "call": "...", "at": "..."}` to `jobs.jsonl`. On a Slurm login node run only editing, submitting and short serial checks (<= 10 s); heavier work goes to a CPU job.
3. Every job records its own end and exits with its workload code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0178/jobs.jsonl; exit $rc' > <log> 2>&1`
   Start detached local jobs with `source scripts/kit.sh; spawn <log> <log> bash -c '...'`, never `nohup ... &`.

**Cleanup:** delete temporary files before ending (`python3 scripts/unused.py <path>` first) and list kept/deleted paths under `Cleanup` in `pN.md`.
