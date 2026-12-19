# Trial of process/ideas/1220-0719-G_80-S2 (fixed text, written by scripts/idea.py from the selection: never edit it)

Basis: selection process/ideas/1220-0719-G_80-S2
Method: selected process/ideas/1220-0719-G_80-S2
Plan step: 1220-0719-G_80 S2
Question: At fixed HX1017 widths, does SR-q (A1) or the phase-independent decode (B2) beat nearest HX1017 on generated accuracy? Does quad's ZebraLogic finished-answer loss come from the edge bias (C2) or from re-encode noise (C1)?
Goal metric: Free-generation accuracy on MATH and ZebraLogic, 16,384-token cap, two seeds, capped answers scored zero, at equal measured state bytes (HX1017 ledger 6,997,856 B).; useful margin +2.5 pp MATH with a positive paired 95% lower bound and no resolved ZebraLogic loss; this is the prior E-0170 lock, as the S2 margin is unknown (evidence block, margin field). No ZebraLogic-specific margin is on record, so I apply the same +2.5 pp.
Contrast: Four arms, all at HX1017 widths, with the same K3 KIVI g128, PW-S8, 128-token chunk path, AWQ W4 weights and per-head widths. (1) Nearest HX1017 (incumbent). (2) Quad subtractive dither (shared control). (3) A1 SR-q: stochastic rounding on the 2-bit grid with the quad hash, plain nearest decode, one int32 encode count per row. (4) B2: quad encode and phase unchanged, decode as rf*c*z with no clamp(z-2d). The only differences are the 2-bit encode and decode rules.
Reference: Nearest HX1017 at 66.24 MATH / 78.21 ZebraLogic (E-0169 p5, process/readings/E-0169-p5/reading.md). Quad on DB7 widths scored 68.44 / 70.70 (E-0170 fin).
Controls: Quad on HX1017 is the shared control for both remedies: it is B2's reference (same encode, different decode) and A1's reference (same hash, subtractive rule). Nearest HX1017 is the incumbent. B2's own simplest control (the iid encoder with the direct decode) is not run; quad serves as its control.
Units: The 930 MATH and 546 ZebraLogic development items with seed labels 162001/162002, which E-0169 and E-0170 already scored. The nearest-HX1017 cells already exist and are reused if the decode path is bit-identical; otherwise they are re-run.; untouched, never read here: The E-0172 audit set (441 MATH and 546 ZebraLogic items, zero recorded E-0169 overlap) is not touched. A winner is confirmed there in a later cycle.
Precision: Observed paired SE for quad vs nearest DB7 was 1.15 pp MATH (930 items x 2 seeds, clustered by item) and 1.61 pp ZebraLogic (546 x 2). With about 1.2 and 1.6 pp, a 95% lower bound above 0 needs a gap of about 2.4 pp on MATH and about 3.2 pp on ZebraLogic. The +2.5 pp margin is reachable on MATH. On ZebraLogic only gaps of about 3.2 pp or more are resolvable. Arm-vs-arm SE is assumed similar and is measured in the trial.
Budget: About 7 GPU-h per arm (E-0170 projection for MATH plus ZebraLogic). Three new arms (quad, A1, B2) come to about 21 GPU-h, plus 4.5 if nearest HX1017 must be re-run. The A1 replay gate (0.2 GPU-h), and B2 replay (0.2) are Stage 0. Stages: 0 replay about 0.5 GPU-h, then ZebraLogic scoring of the three arms in stages of about 4 h, then MATH. The total is about 22-26 GPU-h, under the 64 GPU-h standing cap.
Prediction: A1 70 / 80 and B2 69 / 76.5 (MATH / ZebraLogic; A1 and B2 forecast files) vs nearest HX1017 66.24 / 78.21 (E-0169 p5); quad on HX1017 is forecast at 69-70 / 72-74 (guess, not measured).
Contribution: new — A1 and B2 decide a rounding rule that leaves unchanged state content unchanged (A1) or reconstructs saturated levels exactly (B2), and they separate the two causes, vs quad's subtractive re-dither on every step, which adds U[-1,1]*s error to every element and decodes saturated elements to 2.75*s.; source: process/ideas/1220-0719-G_80-S2/select.md
Stop if: Stage 0 forced replay (at most 1 GPU-h). A1 is dropped if its relative state error at t=63 is above 0.3155 (nearest's value) or it diverges. B2 is dropped if forced replay diverges. If both are dropped, no scoring is run. Neither condition is met by a recorded number, since SR-q and the B2 decode have not been replayed.
Analysis: Already follows from the record: quad's gain on MATH comes from cap rescue (cap share 46.45% to 28.71%), and 107 of its 129 ZebraLogic finished errors are cells that nearest DB7 had correct. Quad on HX1017 widths has not been measured. The unknown this trial measures is whether removing the C2 bias (B2) or both C1 and C2 (A1) restores ZebraLogic finished accuracy while keeping the cap rescue.
Derivation: none — the remedies' causes and equations are below and in process/ideas/1220-0719-G_80-S2
Already measured: process/ideas/1220-0719-G_80-S2/evidence.md, failed attempts
Plan: the goal's final score of every arm on the same units, in this one call

Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.

Decision:
- A1 beats nearest HX1017 on MATH by >= 2.5 pp with a positive lower bound, and ZebraLogic is not resolved lower -> A1 becomes the candidate codec, to be confirmed on the E-0172 reserved set and then kernel-optimized
- B2 beats quad by a paired lower bound > 0 on ZebraLogic but A1 does not beat B2 -> C2 (edge bias) is the cause; keep the direct decode and drop the stochastic encode
- A1 beats both B2 and quad on ZebraLogic by a paired lower bound > 0 -> C1 (re-encode noise) matters beyond C2; test A2 (per-head mode) and B1 next
- Quad on HX1017 is at or above both remedies -> the control wins; the rounding rule is not the cause on this plan, so stop rounding changes and keep nearest HX1017
- No arm separates from nearest HX1017 or from the control within the precision of about 1.2 pp MATH and 1.6 pp ZebraLogic -> too imprecise; take the best arm to the reserved E-0172 set at larger n, or stop if the gap is under 1 pp

## Remedy A1
- name: Idempotent unbiased stochastic rounding of the 2-bit state (SR-q)
- cause: C1: subtractive dither adds U[-1,1]*s error on every re-encode, even of unchanged content (E-0170 p1: one encode per decode step; quad worse than rtn in 58% of heads at t=63, 37% at t=511). C2: the clamp(z-2d) edge has a -0.25*s inward bias. Stochastic rounding maps grid points to themselves and never reconstructs outside [-3,3].
- objective: Levels L={-3,-1,1,3}. y=clamp(U/s,-3,3), s=rf*c from the unchanged fit. l=min(2*floor((y+3)/2)-3, 1). r=(y-l)/2 in [0,1]. u=(P_t>>8)*2^-24 with quad's P_t=(t^2*0x9E3779B9 + t*psi) mod 2^32 and psi=H(H(key)^0xA5170001). z = l+2 if u<r, else z = l. Decode x=s*z, which is the unchanged nearest decode. E[x]=U and Var=4s^2 r(1-r); the variance is 0 when y is on a level.
- changed_choice: 1. The 2-bit encode replaces the subtractive rule with the rule above (kernel switch DM=3), on every width-2 head of HX1017. 2. The decode is the plain nearest decode: no phase and no hash. 3. One shared int32 encode count per row (4 B), replacing quad's 96 B of per-layer counts and 4 B of seed. 4. Widths stay at HX1017, with K3 KIVI g128, PW-S8 and the chunk path unchanged.
- incumbent_choice: Nearest HX1017 rounds every 2-bit element to the nearest level each step and drops updates under half a step. Quad adds a fresh subtractive phase on every element every step and decodes z-2d with a clamp.
- example: Element on level 1, scale unchanged. Untouched (y=1.00): nearest -> 1 (error 0); quad -> 1+U[-1,1] (variance 1/3); SR-q -> 1 (error 0). Small update (y=1.10): nearest -> 1 (0.10 lost every step); quad -> unbiased, variance 1/3; SR-q -> 3 with p=0.05, else 1 (unbiased, variance 0.19). Saturated element (y=3): quad -> mean 2.75; SR-q -> 3.
- predicted: MATH 70 ± 4, ZebraLogic 80 ± 3 (fresh S2 items, HX1017 widths). Derived as follows. Cap rescue is kept near quad's (unbiased like quad). The ZebraLogic finished-accuracy drop shrinks from quad's -11.8 pp (97.52 -> 85.68, E-0170 fin) to at most -4 pp. Start from nearest HX1017's 66.24/78.21 (E-0169 p5). Replay gate before scoring: relative state error at t=63 at or below rtn's 0.3155, and at t=511 between quad's 0.4022 and rtn's 0.5683, with no divergence.
- rival_predicts: If C1/C2 are wrong, the doubled variance on moving content makes SR-q no better than quad. Forecast for quad on HX1017: MATH 69 ± 4, ZebraLogic 72 ± 4 (DB7 deltas +16.29/+2.29 shrunk because HX1017 has fewer caps left; guess). SR-q would then be about 68/71. Nearest HX1017: 66.24/78.21 (measured).
- falsifier: ZebraLogic finished-answer accuracy under SR-q below 90%, or ZebraLogic not above nearest HX1017 (paired lower bound <= 0). The replay gate failing at t=63 (above 0.3155) also retires it before any scoring.
- control: Quad on HX1017 widths: same hash, same counter, subtractive rule. Nearest HX1017 as the second arm.
- nearest_method: Lost in Rounding (arXiv 2611.12127): conditionally unbiased SR for bf16 GDN writeback at a fixed width. Here it is used on a 2-bit grid with refit factors and a seedless quadratic-phase generator, chosen because grid points stay idempotent where subtractive dither is not.
- cost: Build: one constexpr branch in patch170's encode, decode reuses rtn; torch oracle from dithlib170. About 22 added integer ops per element on encode only, against quad's 60 and iid's 41. Kernel step about 24 ms against rtn 21.0 and quad 29.6 (linear in measured op counts; derived). State arrays identical; bookkeeping 32 bits per row, inside HX1017's 512 B ledger slack. GPU-h: replay 0.2 plus about 7 per arm on MATH and ZebraLogic (E-0170 projection), under 64.

## Remedy B2
- name: R2 — Phase-independent reconstruction
- cause: C2. Clipped subtractive decoding contracts normalized endpoints from magnitude 3 to an expected 2.75 under uniform phases.
- objective: Reconstruct both saturation endpoints exactly and preserve the interior mean under uniform phase.
- changed_choice: Keep quad phase, fit, code selection and packing unchanged. Decode as rf times c times signed level z, with zero for zero scale. Apply identically in prefill and decode. Preserve PW-S8 and all other widths.
- incumbent_choice: Quad decodes scale times clamp(z minus twice the phase, -3, 3).
- example: At the recorded initial phase -0.5 and normalized input -3, both store -3. Quad reconstructs -2. R2 reconstructs -3.
- predicted: 69 ± 5 / 76.5 ± 5. Quad forecast plus the tentative 2.45 pp endpoint recovery on Zebra, minus 1 pp MATH for interior variance.
- rival_predicts: 65 ± 6 / 72 ± 6 if interior diffusion dominates. Quad 70 ± 5 / 74 ± 5.
- falsifier: Retire on divergent forced replay, or if the paired upper 95% bound excludes a 2 pp Zebra gain over quad.
- control: Same direct decoder with the existing iid encoder, forecast 67 ± 5 / 74 ± 5.
- nearest_method: Lost in Rounding, arXiv 2611.12127. Uses fixed two-bit reconstruction levels with the existing quadratic encoder instead of bf16 stochastic rounding.
- cost: Estimated 1 engineering day and 14 GPU-h including scoring. Zero added persistent bytes. Remove approximately 28 of 60 integer operations per element per token and all decoder phase arithmetic. Estimated 3100–3700 tok/s.

Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a remedy cannot be built as written, stop and report it.
<!-- end of the fixed text -->

## Operations
Preflight: first stage — one unit of every arm through the whole path to the final score, on the machine and environment of the run; deployment conditions do not stop it
Executor: sonnet.

**This call (p1) = build and qualify the two remedies, then lock and launch the scoring.**
1. Start from E-0170's engine (experiments/E-0170/results/probes/p1.md, code/patch170.py, d170.py; gs15 /SSD/actquant_rloop/E-0170/eng) and E-0171's work if its p1.md exists (bit-identical faster kernel): add A1 SR-q and B2 direct decode behind the same constexpr switch; switch off = original bit for bit (E-0170 sha256 check).
2. Reference parity (torch) and the forced-replay state-error screen on E-0170's two captures (rtn, quad, iid, SR-q, B2) at 255 / 511, as E-0170 p1 item 1.
3. HX1017 plan: experiments/E-0159 / gs15 E-0169/p4/PLANS/HX1017.pt; ledger 6,997,856 B for all four arms (+ counters as charged by the fixed text).
4. Lock (results/lock/LOCK173.json) before any verdict row: arms, plan hash, code hashes, the E-0169 MATH/ZebraLogic manifests (unchanged), seeds 162001/162002, analysis (paired, item-clustered, the fixed text's margins). Reuse nearest-HX1017 rows from E-0169 p4/score only if the decode path is bit-identical; else rerun.
5. Throughput: matched-workload tok/s for nearest, quad, SR-q, B2 on one GPU alone (same fixed row mix).
6. Launch the scoring queue (one worker per GPU) on the GPUs available under Where; write results/probes/p1.md with run ids, eta,  (collect + analysis commands), status: launched.
Budget of this call: 30 GPU-h incl. scoring.

**All calls.** "It is large", "not built yet" or "the harness is missing" is no stop condition; only the fixed text's `Stop if:` is; a deployment figure never stops a scientific step. Preflight first, then code, run, check, repair, go on.

**Rules.** Never sacct, scontrol write batch_script, pkill, killall, pgrep -f, find /, docker prune; never read ~/.ssh, ~/.claude, ~/.codex/auth.json or HF_TOKEN; print no environment variables; kill only exact PIDs you started. Never shorten a generation: 16,384 tokens from the original prompt. Long-input tasks are deferred (user G-99): no RULER. Never edit E-0163..E-0172 folders: copy. Commit nothing.

**Where.** gs15 inside aqrl_main: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. gs15 GPU 0 belongs to E-0171 and GPUs 1-7 to E-0172 until their release lines (experiments/E-0171/jobs.jsonl, E-0172/jobs.jsonl): take a gs15 GPU only after its release line and < 100 MiB for 60 s. Before that, GPU work goes to Slurm RTXPro6000 (`-p RTXPro6000 -q normal`, tf5 image via experiments/E-0098/code/slurm98.sbatch: bitwise equal to gs15; job scratch /local-data/user-data/leesangjun/job_<id>; up to 4 jobs; 4 CPU per GPU; no --time); copy what a job needs to /data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>. Record every run in jobs.jsonl (run_id, where, gpus, status, eta).

---
# Probe executor: run E-0173 probe

You run one development probe (no prereg lock, no full run, no `report.md`), write `experiments/E-0173/results/probes/pN.md`, and stop. Run every command from the project root. Never run held-out evaluation units.

**One non-interactive turn.** When you end, your process exits: background Bash tasks or pollers are refused. Wait in the foreground only up to ~20 min total (each sleep loop <= 10 min, one blocking wait on the end marker); anything longer is a detached job (`spawn`) handed over in `pN.md` with its run id, then end.

**Batch to save turns.** Send independent reads/checks/edits in one message; chain dependent steps in one script that stops on first failure and prints counts, failing line and log path.

**Start from the brief.** Begin at its "Start from" block; open other files only when a named dependency needs them. Write only inside `experiments/E-0173/` (`code/`, `results/`, `jobs.jsonl`) unless the brief names project code; never edit the kit (`PROCESS.md`, `prompts/`, `scripts/`, `hooks/`). Never edit a file a running job reads.

**Analysis rule.** Never judge by average alone. Break metrics down by task, model, setting and constraint, and inspect real outputs (tokens, lengths, failure types, examples) and model signals (logits, margins) where available.

**Harness, setup check and screen.**
- Reuse the family harness (`Start from` or `experiments/E-0173/code/harness/`) with arguments; tag its version in `pN.md`. Skip arms whose outputs already validate for the same config.
- **Preflight first** (the brief's `Preflight:` line): one unit through every stage to the final number, in the environment and on the kind of machine the run will use, before you prepare or launch anything large, with the launch's own command and configuration (only fewer units). Then multiply its measured size and time by the whole run and compare: peak storage with the free space now (the brief's `Resources:` command), GPU-hours with `python3 scripts/budget.py E-0173 --plan <GPU-h> --cap <cap>` (exit 1 = over), again before every later launch; what does not fit is not started (`status: prepared`, with the numbers). It fails -> fix what is yours to fix and try once more; else stop, `status: failed`, with the cause. Never end after only reading and checking inputs: do the first stage.
- Before any grid: run one smoke that checks paths/imports/inputs/memory, reference-vs-self = 0, no-op arm ~ 0, signal > 2 SE on a few units, exact input/control identities (path, size, mtime/hash, split), and wall-clock ETA. Record under `Inputs` in `pN.md`. On any failure, stop with `status: failed` and do not launch the grid. Apply `Stop if:` the same way between stages.
- Screen every arm on a small slice (32 units default) before running all dev units; stop degenerate arms (mostly capped/looping) unless measuring that behavior.
- Batch evaluations (same padded batch shape across arms), cache shared prefixes, and shard across assigned lanes. Report units/s, GPU use and wall time per arm. Read/download models and data only in the brief's `Assets` / `Download` paths.

**Brief kinds:**
- **prepare-only**: write and smoke code, record exact launch commands/GPUs/ETA under `Launch` in `pN.md`, `status: prepared`.
- **prepare-and-launch**: same, then launch on free assigned lanes (`jobs.jsonl` below), `status: launched` (or `prepared` if busy).
- **fact probe / First test / trial**: run the exact arms and controls on the named dev units; report per-unit/level numbers, paired differences with SEs, and every comparison made; end `pN.md` with `status: probed` (or `failed` and why).

**Jobs (`experiments/E-0173/jobs.jsonl`):**
1. Before launching, append a line with `run_id` (`E-0173-pN-<what>`), `launched` (local ISO time), `where`, `gpus`, `gpu_ids`, `gpu_type`, `log`, `cmd`, `code_rev`, `status: "running"`, `host` (`hostname -s`), `eta` (local ISO time), plus `artifact_digest`/`build_host_type` for shared artifacts and `supersedes`/`failed_because`/`changed` for reruns. Then launch, then append `{"run_id": ..., "event": "submitted", "job_id": ...}` (or `"pid"`). Never edit existing lines; update ETA with `{"run_id": ..., "event": "eta", "eta": ..., "why": ...}`.
2. Use only the GPUs assigned in the brief (`CUDA_VISIBLE_DEVICES`) or SLURM. Check `watch.py --lanes` first. Release GPUs as soon as your last run on them ends by appending `{"exp": "E-0173", "event": "release", "lanes": "...", "call": "...", "at": "..."}` to `jobs.jsonl`. On a Slurm login node run only editing, submitting and short serial checks (<= 10 s); heavier work goes to a CPU job.
3. Every job records its own end and exits with its workload code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0173/jobs.jsonl; exit $rc' > <log> 2>&1`
   Start detached local jobs with `source scripts/kit.sh; spawn <log> <log> bash -c '...'`, never `nohup ... &`.

**Cleanup:** delete temporary files before ending (`python3 scripts/unused.py <path>` first) and list kept/deleted paths under `Cleanup` in `pN.md`.
Resources: slurm 4; writes 60 GB to /SSD/actquant_rloop/E-0173, free 339 GB (df -h /SSD on gs15); gpu_h 30 of 64
