# Executor: implement and run E-0038

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0038/report.md`, so
everything else goes to files. Run every command from the project root.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

## Rules
0. **First**, if `experiments/E-0038/report.md` does not exist, copy `templates/report.md` there (`status: running`);
   if it exists (a later call), continue it. Update it at every milestone. A turn or budget limit can end you at any point; the report on disk is all the PI gets.
1. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
2. Write only inside `experiments/E-0038/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project
   code to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
3. Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run
   it once. Send long output to files under `results/` and read only the parts you need.
4. **Before launching any job**, append its line to `experiments/E-0038/jobs.jsonl` (see templates/jobs.example.jsonl):
   run_id (`E-0038-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number),
   gpu_ids, gpu_type, log, cmd, code_rev, status "running". Then launch, then append a second
   line `{"run_id": ..., "event": "submitted", "job_id": ...}` (or `"pid"`) — never edit a line: the job may be
   writing its end line at the same moment.
5. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle.
6. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0038/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A job on a server that cannot see the project folder
   leaves only the log stamps; the PI adds its line at the check.
7. **Smoke first.** Run the sanity test (record expected value, actual value and tolerance in `results/smoke/smoke.md`), then 1-2
   units through the production scorer, writing to `results/smoke/` (never mixed with the full run's files). It must
   write `results/smoke/per_unit.jsonl` (one line
   per unit and arm: {"metric", "group", "unit", "value"}, plus "split" when the prereg splits units, plus
   `"by": {factor: level}` for every factor in the prereg's `Breakdown` line) and
   `results/smoke/metrics.json`. Then check it with `python scripts/score.py experiments/E-0038 --results results/smoke`:
   every win / kill row must show a value and no `problems`. Record the output and the code hash (`find code -type f
   | sort | xargs sha256sum | sha256sum`, run inside `experiments/E-0038`) in `results/smoke/smoke.md` (the auditor
   reads it) and in report.md. No full run before this passes on the current code; change
   the code afterwards and you smoke again. If the smoke job waits in a
   queue for more than a few minutes, do not wait: set report.md `status: smoke_pending` with its run id and end.
   Nothing re-invokes you; the PI starts a new executor call to continue after the smoke.
8. **Full run, then stop.** Launch the registered arms / seeds / shards (never more) as separate detached jobs (rules
   4-6), check each started, write `code/finalize.sh` (turns the raw outputs into the complete per_unit.jsonl and, when it
   succeeds, writes `results/finalize.done` listing the run ids it used), set
   report.md `status: running` with the run ids, and end. Do not wait, poll or sleep; the PI's check reconciles the
   jobs. A full run under ~10 minutes may run in the foreground: then run finalize.sh and
   `python scripts/score.py experiments/E-0038 --out experiments/E-0038/verdict.json` and set `status: done`.
9. Large artifacts (checkpoints > 1 GB) never under the project root: use the asset folder named in the site rules.
10. Use the prereg's units, arms, seeds and budget exactly. Facts only; no interpretation.
10b. Record per unit and arm what the prereg's `Recorded` line names (the generated output, its token count, the
   signals such as logits / margins / probabilities) in `results/outputs.jsonl` (large arrays as files it points
   to). In report.md "Breakdown and outputs": score.py's per-level table, the failure types you counted in the
   outputs, and 2-3 real examples per arm (a win, a loss), quoted, with their signals.
11. In report.md "Calls", add one line for this call: date, what you did, every file you changed.

Your final message: one line (the status and the report path).

## Site notes
# Site notes for executors (actquant, append to every executor brief)

- Project root (records): /login2-data/leesangjun/SJ/actquant/rloop. Code and data: /login2-data/leesangjun/SJ/actquant/search
  (read its CLAUDE.md section you need; probes `tests/*.py`, judges `tests/analysis/*.py`). Write new scripts in
  `experiments/<E>/code/` (or new files under search/tests/rloop/); never edit an existing probe or shared helper in
  place — a change to a shared file of search/ is a prereg change: report `blocked`.
- You are on the shared login node: only edit files, submit / inspect jobs and read small outputs there. Every
  computation (GPU or CPU) runs as a Slurm job you submit yourself. No `python -m rloop` (the engine is gone).
- Every job runs inside the actquant docker image through `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<cmd>"`
  (cwd inside = /NAS/SJ/actquant/search; /login2-data/leesangjun is mounted at its own path, /data-store1/leesangjun/SSD is /SSD;
  /login2-data/leesangjun/SJ is also /NAS/SJ). Start every command with
  `pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && `.
- GPU probe (one L40S): 
  `sbatch -p L40S -q normal --gres=gpu:1 --cpus-per-task=4 --mem=64G -J aqrl_<run_id> -o /login2-data/leesangjun/SJ/actquant/rloop/experiments/<E>/results/logs/<run_id>.log --wrap "bash -c 'echo START \$(date +%s) \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh \"pip install ... && python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/<E>/code/x.py ...\"; rc=\$?; echo EXIT \$rc \$(date +%s); exit \$rc'"`
- Benchmarks (HELMET / LongBench / RULER generations): `-p A100-80GB -q add_hpgpu --exclude=n65,n84,n49,n80,n60`
  (H200 also allowed), same GPU type within any comparison; LONGBENCH_MAXLEN=16384 on every LongBench run. Never
  RTXPro6000 (the image has no kernels there). A benchmark on any other GPU type needs the user's approval.
- CPU job: `sbatch -p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G -J aqrl_<run_id> -o <log> --wrap "..."`
  (same START / EXIT stamps, same cpu_job.sh wrapper). Never heavy work on the login node.
- Every job name starts with `aqrl_`. 4 CPUs per GPU. No --time. Queues are congested: a pending job is not a failure.
  After sbatch, append the launch line to experiments/<E>/jobs.jsonl (`"where": "slurm:<id>"`) and check
  `squeue -h -j <id> -o %T,%r` once. sacct is not used on this cluster: run time comes from the START / EXIT stamps.
- Never run `sacct`, `scontrol write batch_script`, `pkill -f` / `pgrep -f`, or `find /`. Kill only exact PIDs; cancel
  only job ids you created; never touch other jobs (dkrm*, rmc*, p12*, p1110*, gent_*, t1*, de*, rec_*, safety*,
  blkchk*, qt_*). After `scancel` of a RUNNING docker job, queue the ghost cleanup on its node:
  `sbatch -J ghost_<node> -p <partition> -q <qos> -w <node> --gres=gpu:1 --cpus-per-task=1 --mem=4G -o /login2-data/leesangjun/out/actquant/cpu/ghost_<node>_%j.out --wrap "bash /login2-data/leesangjun/SJ/tools/rm_ghost_containers.sh"`.
- Never read or print HF_TOKEN (read sbatch scripts only through `grep -v HF_TOKEN`); never read ~/.ssh, ~/.claude,
  ~/.codex/auth.json. Never edit a .sh / .py used by a running job in place (write .new, then mv). Jobs delete their
  own temporary files. No git commits.
- Smoke-test every new probe on ONE item (one Slurm job) before the full run (12-02: an OOM and a missing no_grad
  cost two runs); torch.no_grad / inference_mode in every forward.
- Disk: raw arrays and result files above ~50 MB go to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>/` (in the
  container `/SSD/SJ/actquant_rloop/<E>/`) with a pointer file in results/.
- Assets: Qwen3-8B 16K; the J archive `search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats` (10,520
  configs with J); verdict outputs per arm under `search/save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100`; logit
  passes under `search/save/logit/`; configs in `archs.csv` of each arm directory. Memory budgets 4.548 … 6.368 GiB
  (CHARTER §4), memory <= b is a hard bound for every arm (search/compute_mem.py).
## Charter limits
## 3. Scope / Non-goals
**In scope**
- New benchmark-free search metrics. Each must be derived from a theory of how quantization error reaches the decisions that benchmarks score.
- New search or selection METHODS over the W / KV / pruning space.
- Diagnostics on existing intact configurations that explain why a baseline wins, with tokens, logits and generated outputs as evidence.
- Prospective selection trials, with picks locked before fresh verdict items are scored.

**Out of scope (must not be proposed)**
- Any J variant as a new metric. J = token-averaged JSD to FP16 on 16 gov_report documents. Excluded variants include other JSD / KL / CE forms, windows, corpora, lengths, token weightings, power and tail means.
- Using the knapsack's configs or allocations in any way, including:
  - seeding from them;
  - hybrids and part swaps;
  - configs matched to their allocation;
  - priors derived from them;
  - "why" ablations built from them.
  The knapsack is an unchanged comparator only.
- Benchmark (verdict) data in calibration, metric design or selection. Verdict items may only JUDGE or serve as a labelled diagnosis.
- Additivity / decomposition / rate-distortion / Lagrangian analyses of the loss.
- Racing, successive elimination or partial-document scoring of candidates.
- Heuristic, easy or incremental ideas: hand-tuned constants, bins, margins, model-specific fixes.
- (Proposal rule, PROCESS.md) Never propose easy, heuristic, incremental or superficial ideas: a knob, threshold, prompt or pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the field believes or does. A method is not a tweak when its design follows from an established mechanism or a published failure and it is tested against the strongest existing method at matched cost.

**Contributions:** both — new search METHODS and new search METRICS (§1), each derived from a stated mechanism and tested against knapsack and grid at matched memory; diagnostics count only when they state which metric or method their answer changes.

## 2b. Weak for this project
<!-- proposed by the PI on 12-07 from the engine-era records; the user confirms or edits (decisions Q-002) -->
- Another fidelity-to-FP16 reading of prose (about 100 attempts, G-0001..; every one ranks the knapsack below s0le at 5.155 / 5.762).
- A selector over the existing verdict-scored pool (its oracle already loses by 1.01 / 0.92, C-0003).
- A verdict diagnostic with no search metric or method downstream (T14 / E-0027: floor and parser effects, no decision changed).
- An accounting audit of past runs that cannot change a future allocation (C-0142: no past run applied the screen).
- Coverage / diversity variants of the stage-2 proposal step without a model of why productive proposals cluster (E-0034, E-0041).
- Repeats of graveyard items (`knowledge/graveyard.jsonl`, `context/LEDGER.md`) without a met `revive_if`.

## 4. Baseline (S0 calibration target)
## 5. Resources & Constraints
- Compute: SLURM.
  - Probes: L40S, QOS normal. The actquant docker image does NOT run on RTXPro6000.
  - Benchmarks: A100-80GB or H200, QOS add_hpgpu. Same GPU type within any comparison.
  - The queues are congested (hundreds pending), so expect hours of waiting.
- GPUs are plentiful (PI, 12-03): many Slurm GPUs may be used at once. Total GPU-hour budget for this charter: 1500 GPU-h (`budget.gpu_h_cap`).
- Max GPU-hours per single experiment: 64. Anything larger needs PI approval (blocking escalation).
- Breadth is expected: run several independent hypotheses / PoCs in parallel threads (`split`), each with its own minimal PoC, instead of one serial chain. A pending diagnostic never blocks GPU PoCs of other threads.
- Code and data: `/login2-data/leesangjun/SJ/actquant/search`.
  - Probes: `tests/*.py`.
  - Judges: `tests/analysis/*.py`.
  - Archive: `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats` (10,520 configs with J).
  - Verdict outputs: as in §4.
  - Configs: `archs.csv` per arm directory.
- Running a GPU job:
  - Wrap the command in the docker job script: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/<probe>.py ..."`.
  - Submit it with sbatch as in `process/site_notes.md` (job name `aqrl_*`, START / EXIT log stamps, a jobs.jsonl line per run). It runs inside the search directory in the container. (12-07: the engine and `python -m rloop job` are gone.)
  - CPU analysis: `sbatch -p cpu-max10 -q nogpu --job-name=aqrl_<name> ... sbatch/actquant/cpu_job.sh python3 -u <script>`. Never heavy work on the login node. Every Slurm job of this project is named `aqrl_*`.
  - Raw arrays and other result files above ~50 MB go to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/<E-id>/` with a pointer file in `results/`; experiment folders are copied into every model call.
- Every new probe gets a one-item smoke job (results/smoke/) before the full run, wrapped like every job. (12-04: E-0023's prose one-item line failed with rc 127.)
- Smoke-test every new probe on ONE item before submitting. Two jobs were lost on 12-02 to an OOM and a missing no_grad.

## 6. What I already know (tacit knowledge)
## Directives for executors
- D-002 · 2026-12-02 · all · "Observation, Research Gap and Hypothesis are the MOST important part. Verify every gap against literature found in this session. Derive hypotheses from named observations + a stated theory, not post hoc from a losing cell."
- D-003 · 2026-12-02 · all · "Consider previous attempts (context/LEDGER.md, knowledge/graveyard.jsonl) and name the nearest previous attempt for every proposal. Part swaps, hybrids and allocation-matched configs were already done (Nov 4-18, Dec 1-2). Never again: the knapsack is a baseline only."
- D-004 · 2026-12-01 · all · "Never judge by the averaged score alone. Every rule names per-task results at every budget, generated tokens / output types, and a logit reading that can change the decision."
- D-005 · 2026-11-28 / 11-01 · all · "No J variants as new search metrics. No benchmark data in calibration or selection. No racing / partial-document scoring."
- D-006 · 2026-11-24 · all · "Stage-2 search budget is 50 x 200, no extension rounds. Memory is a hard upper bound (memory <= b) for every arm."
- D-007 · 2026-11-20 · all · "One procedure, objective and set of global hyperparameters for every model and length (1K-1M); demonstrate on Qwen3-8B and Llama-3.1-8B at 16-128K before other models."
- D-008 · 2026-11-05 / 11-06 · all · "Start from a mathematical model of perturbation, propagation and task effect. Check related work before spending compute. No additivity / decomposition analyses. Stage 1 is not the default suspect: show allocation-level reach failure at a SIMILAR budget AND that allocation-matched configs lose, before blaming stage 1 (but never build knapsack-matched configs)."
- D-009 · 2026-12-02 · all · "Before ANY selector proposal: compute its retrospective upper bound inside its permitted candidate set (R14: the five independent arms' oracle loses by 1.01 / 0.92)."
- D-010 · 2026-12-02 · exec · "Smoke-test every new probe on one item before submitting (12-02: OOM + missing no_grad cost a run)."
- D-011 · 2026-12-02 · exec · Operations and security (as recorded): probes on L40S (QOS normal); benchmarks on A100-80GB / H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60); never RTXPro6000; 4 CPUs per GPU; no --time; never sacct, `scontrol write batch_script`, pkill -f / pgrep -f, find /; kill only exact PIDs; cancel only own job ids; ghost-container cleanup after scancel of a running docker job; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit a file used by a running job in place; LONGBENCH_MAXLEN=16384 on every LongBench run; commit only when the user asks.
- D-013 · 2026-12-03 · all · "GPUs are plentiful; use many Slurm GPUs in parallel. Budget 1500 GPU-h total, 64 GPU-h per experiment." (+ 12-03 02:30: the prospective verdict uses the task families that still have verified fresh items — json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150 — reported per task with tokens and logits, labelled 'fresh six-task'; LongBench-16K, msmarco, TREC only on the historical panel; success = positive lower bounds at 5.155 and 5.762 on the fresh six-task verdict plus no significant loss on the historical panel.)
- D-014 · 2026-12-04 · all · "NO pivot now (E-0022: 0 of 40 band-uniform draws reach the knapsack). The question is a search METHOD question, not a space question. A pivot stays a blocking human decision and is not to be raised again on this evidence alone. E-0022's raw outputs are the reusable pool."
## GPUs: Slurm allocates (A100-80GB for verdict re-runs, as the prereg's step 4; CPU for analyze)
## This call
Fix round. This experiment was run by the old rloop engine, which is gone (no `python -m rloop`; submit jobs with
sbatch as in the site notes, job names aqrl_E-0038-<what>). Read first: `experiments/E-0038/exec_report.md` (engine
report; continue it in a new `report.md` from templates/report.md, facts carried over) and the prereg.
Previous status: the driver `code/driver.sh` (engine wrapper; do not reuse it — write its remaining steps as sbatch
submissions) finished steps 1-4 and failed at step 5:
`[12-04 21:23:53] FAIL analyze` — job 20261204-212237_5aeaca (log results/jobs/20261204-212237_5aeaca_cpu_job.log):
`t13_dependency_poc.py line 609 phase_analyze: AssertionError: 884 panel items without output`.
In step 4 (verdict, 12-04 18:51) four of six jobs ended rc 1: 20261204-185129_{630ae8,de53b2,421134,d2dca2}
(logs in results/jobs/); 0c5106 and 64eb1a ended rc 0. jobs.jsonl in experiments/E-0038/ has every run.
Do now: diagnose why those four verdict jobs failed (their logs, grep -v HF_TOKEN), fix the cause in a copy under
code/ (never edit search/tests/rloop/t13_dependency_poc.py in place while any job uses it; list any file you change
outside the experiment folder), re-run only the missing verdict outputs as new runs with `"supersedes": "<old
run_id>"` (smoke one item of the fixed path first, rule 7), write `code/finalize.sh` (the analyze phase ->
results/per_unit.jsonl in the scorer's format for the prereg's ```predictions rows, with "by" per task and cap, and
results/outputs.jsonl with generated outputs and logits per item and arm), set report.md `status: running` with the
run ids, and end. If the failure means the prereg cannot run as written (e.g. a registered input is missing), write
`status: infeasible` or `blocked` with the smallest fix. Stay within the prereg's GPU-h budget (count the engine
runs already spent: sum gpu_h in jobs.jsonl).
