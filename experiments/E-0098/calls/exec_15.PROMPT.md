# Executor: E-0098 exec_15 (engine98k: state codec fused into the GDN step + tail / batch fixes; accept; no production rows)
Executor: opus — new code (fused Triton GDN + state-codec kernels) whose correctness a codec-oracle test must certify

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0098/report.md`, so
everything else goes to files. Run every command from the project root.

**You run as one non-interactive turn.** When you end, your process exits and nothing re-invokes you: a background
task, poller or monitor you start to "notify you later" is never read (background Bash calls are refused). Every
result you need in this call is waited for in the foreground (a sleep loop, each command <= 10 minutes, up to ~20
minutes in all); anything longer is detached (rules 4-6) and handed over in report.md (status, run ids), then you end.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

## Rules
0. **First**, if `experiments/E-0098/report.md` does not exist, copy `templates/report.md` there (`status: running`);
   if it exists (a later call), continue it. Update it at every milestone. A turn or budget limit can end you at any point; the report on disk is all the PI gets.
1. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
2. Write only inside `experiments/E-0098/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project
   code to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
3. Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run
   it once. Send long output to files under `results/` and read only the parts you need.
4. **Before launching any job**, append its line to `experiments/E-0098/jobs.jsonl` (see templates/jobs.example.jsonl):
   run_id (`E-0098-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number),
   gpu_ids, gpu_type, log, cmd, code_rev, status "running". Then launch, then append a second
   line `{"run_id": ..., "event": "submitted", "job_id": ...}` (`job_id` only for a Slurm job; a process on a server or
   here goes in `"pid"`; every launch line carries `"host"`: `hostname -s` of the machine the pid lives on (an ssh run: that server), or
   for a Slurm job of the machine you submit from) — never edit a line: the job may be
   writing its end line at the same moment.
5. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle.
6. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0098/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A job on a server that cannot see the project folder
   leaves only the log stamps; the PI adds its line at the check.
7. **Smoke first.** Run the sanity test (record expected value, actual value and tolerance in `results/smoke/smoke.md`), then 1-2
   units through the production scorer, writing to `results/smoke/` (never mixed with the full run's files). It must
   write `results/smoke/per_unit.jsonl` (one line
   per unit and arm: {"metric", "group", "unit", "value"}, plus "split" when the prereg splits units, plus
   `"by": {factor: level}` for every factor in the prereg's `Breakdown` line) and
   `results/smoke/metrics.json`. Then check it with `python scripts/score.py experiments/E-0098 --results results/smoke`:
   every win / kill row must show a value and no `problems`. Record the output and the code hash (`find code -type f
   | sort | xargs sha256sum | sha256sum`, run inside `experiments/E-0098`) in `results/smoke/smoke.md` (the auditor
   reads it) and in report.md. Add a **known-answer contrast** to smoke.md: one case where the arms' values differ
   by a known amount, and the registered difference computed from it (its sign and size as the prereg's formula
   predicts). No full run before this passes on the current code; change
   the code afterwards and you smoke again. If the smoke job waits in a
   queue for more than a few minutes or will not finish within ~20 minutes, do not wait: set report.md
   `status: smoke_pending` with its run id and end. A smoke that is running and will end sooner: wait for it in the
   foreground (`while ! grep -q '^EXIT' <log>; do sleep 60; done` under `timeout 600`, repeated), then check it.
   Nothing re-invokes you; the PI starts a new executor call to continue after the smoke.
8. **Hand over for the pre-launch check, then stop.** Write `code/launch.sh` (launches exactly the registered arms /
   seeds / shards, never more, as separate detached jobs with their jobs.jsonl lines, rules 4-6) and `code/finalize.sh`
   (turns the raw outputs into the complete per_unit.jsonl and, when it succeeds, writes `results/finalize.done`
   listing the run ids it used); set report.md `status: ready` with the code hash, and end. The PI has the code
   checked against the prereg and launches it (or starts a fix round). Exception: a full run under ~10 minutes may
   run in the foreground right after the smoke: then run finalize.sh and `python scripts/score.py experiments/E-0098
   --out experiments/E-0098/verdict.json` and set `status: done` (the audit checks it). A brief that says "launch after
   the check passed" means: run `bash code/launch.sh` as it is, check each job started, set `status: running` with
   the run ids, and end.
9. Large artifacts (checkpoints > 1 GB) never under the project root: use the asset folder named in the site rules.
10. Use the prereg's units, arms, seeds and budget exactly. Facts only; no interpretation.
10b. Record per unit and arm what the prereg's `Recorded` line names (the generated output, its token count, the
   signals such as logits / margins / probabilities) in `results/outputs.jsonl` (large arrays as files it points
   to). In report.md "Breakdown and outputs": score.py's per-level table, the failure types you counted in the
   outputs, and 2-3 real examples per arm (a win, a loss), quoted, with their signals.
11. In report.md "Calls", add one line for this call: date, what you did, every file you changed.
12. **Never sit stuck.** A command that can run longer than ~10 minutes is a detached job (rules 4-6), never a
   foreground wait. A command that hangs, or a problem you cannot fix within this brief (a dead job, a missing file,
   permission or package, a GPU you cannot get, the same error twice): stop what you started by its exact pid, write
   report.md `status: blocked` (or `failed`) with the failing step, the last lines of evidence and what would unblock
   it, and end. Ending is how the PI learns of it; waiting, polling or retrying the same thing is not.

12b. **Background helpers and heavy work.** A helper that must outlive your turn (a watch loop, queue driver, poller,
   sync) starts only with `source scripts/kit.sh; bg <E> <name> <hours> <cmd...>` (a time limit it cannot pass);
   its remote checks reuse one ssh connection per server (ControlMaster; never a new multi-hop login per poll);
   every other background process you start ends before your call ends. Heavy CPU or disk work (long analyses, scans
   of large folders, mass deletes) runs where the site notes say (a compute node or the GPU server), not on the
   machine you run on.

13. **Clean up before you end** (every call, whatever its status): delete what you created that nothing will read
   again — temporary files and folders, caches and environments you made for this call, scratch outputs, smoke
   leftovers the report does not cite, copies of code or data on other servers, downloaded files only this call
   used, background processes no longer needed. Keep everything the audit and the report need (code/, results/ incl. smoke.md, per_unit.jsonl,
   outputs.jsonl, logs, jobs.jsonl) and anything a still-running job uses. Never delete what you did not create
   or what another experiment or session uses. List in report.md "Cleanup" what you deleted (paths, size) and
   what you left on purpose (with why).

Your final message: one line (the status and the report path).

## Site notes
## gsai-login-2

- Project root (records): /login2-data/leesangjun/SJ/actquant/rloop. Code and data: /login2-data/leesangjun/SJ/actquant/search
  (read its CLAUDE.md section you need; probes `tests/*.py`, judges `tests/analysis/*.py`). Write new scripts in
  `experiments/<E>/code/` (or new files under search/tests/rloop/); never edit an existing probe or shared helper in
  place — a change to a shared file of search/ is a prereg change: report `blocked`.
- GPUs (D-023, D-033): Slurm AND gs15 (default). gs14 only for kernel tests (D-033). Never gs11 or other servers.
- DEFAULT VENUE NOW (D-040, 12-09): Slurm is in maintenance; run everything on gs15 inside the one container
  aqrl_main (actquant:tf5-gs15; mounts /NAS:/NAS and /SSD:/SSD, D-041) with tools/gs15/run.sh (E-0052 makes run.sh use
  aqrl_main: docker exec, never docker run). Old-stack (4.x) code is
  ported to the tf5 stack in search_tf5 rather than run on Slurm.
- gs15 tools (E-0046): tools/gs15/free_gpus.sh; push.sh <E>; run.sh <E> <run_id> <gpu_ids> tf5 "<cmd>" (container
  aqrl_<E>_<run_id> from actquant:tf5-gs15, START / EXIT stamps, prints where); status.sh <E> <run_id>; pull.sh <E>;
  clean.sh <E>. Read tools/gs15/README or the script headers before first use. Slurm tf5 jobs: /login2-data/leesangjun/
  sbatch/actquant/tf5_job.sh (loads /data-store1/leesangjun/images/actquant_tf5_261208.tar).
- gs14 facts (12-08): `ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14`; 8x L40S 46 GB (sm_89), driver 560.35
  (CUDA 12.6: a cu128 build may not load; use cu126 wheels or check first); SHARED (other users, NLP): only GPUs
  with no process and < 1 GB used at launch (12-08 10:58 only GPU 4 was free). Docker root / is 99% full (16 GB
  free): never load an image there; use an image already on gs14 (e.g. pytorch/all_set:2.6.0-cuda12.6-cudnn9-devel)
  and put any env / build under /SSD/actquant_rloop (81 GB free, 96%); delete it when the test ends.
- gs15 facts (12-08): `ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15` (user eco_user, docker group); 8x RTX PRO 6000
  Blackwell 96 GB (sm_120), driver 580.178 (CUDA 13.0). SHARED with other users and the NLP project (containers
  sj_nlp, sj_llmeff, ...): before a launch pick only GPUs with no process and < 1 GB used (`nvidia-smi
  --query-gpu=index,memory.used --format=csv` + `--query-compute-apps`), set CUDA_VISIBLE_DEVICES to them, never
  touch other containers or processes. gs15 does NOT see /home1 or /NAS of the cluster: code and inputs are pushed
  (rsync over the same ssh) to /SSD/actquant_rloop/<E>/ and results pulled back. Docker (D-025, root freed by the
  user: ~104 GB free on 12-08): our images are actquant:tf5-gs15 (FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel,
  transformers 5.26) and actquant:tf4-gs15 (FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel, present there,
  transformers 4.51.3, the recipe of /login2-data/leesangjun/sbatch/actquant/build_pro_image.sh); containers aqrl_<E>_<run>.
  /SSD has ~219 GB free (94%): models in /SSD/huggingface (shared, read-only to us) are reused, our own copies go to
  /SSD/actquant_rloop/models/ and are deleted when no open experiment needs them.
  Bulk transfers use `-o ControlMaster=no -o ControlPath=none` (a shared connection starves the NLP pollers).
- Attention backend (12-08): quant/base.py loads models with flash_attention_2 and SILENTLY falls back to sdpa when
  flash-attn is missing (utils/func.py paths use sdpa). The Slurm image actquant:260518 has flash-attn; the RTXPro6000
  images (actquant:261031pro, tf4/tf5 on gs15) and the tf5 image do not (FA2 does not officially support sm_120).
  Every run records the backend it actually used (`model.config._attn_implementation`) in jobs.jsonl / report.md,
  and arms of one comparison use the same backend (pin it explicitly; never compare an FA2 run with an sdpa run).
  RTXPro6000 numbers are a different GPU type: never compared with L40S / A100 numbers inside one contrast.
- You are on the shared login node: only edit files, submit / inspect jobs and read small outputs there. Every
  computation (GPU or CPU) runs as a Slurm job you submit yourself. No `python -m rloop` (the engine is gone).
- Every job runs inside the actquant docker image through `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<cmd>"`
  (cwd inside = /NAS/SJ/actquant/search; /login2-data/leesangjun is mounted at its own path, /data-store1/leesangjun/SSD is /SSD;
  /login2-data/leesangjun/SJ is also /NAS/SJ). Start every command with
  `pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && `.
- Partitions (D-017): list several so a job starts on the first free one. 48 GB pool: `-p L40S,RTX6000ADA,A6000 -q normal`.
  80 GB+ pool: `-p A100-80GB,H200 -q add_hpgpu` (one QOS per job, so the two pools are separate submissions; use the
  shorter queue, `squeue -p <part> -t PD | wc -l`). Never RTXPro6000 (image untested there). When arms of one
  comparison run in DIFFERENT jobs, pin them to one GPU type (`-p <one type>`) and record gpu_type in jobs.jsonl;
  arms computed inside the same job may use any type.
- GPU probe example (shown with L40S; use the pool list above): 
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
- Cleanup (D-022, D-023): before you end, delete every temporary file you created: in the project, under
  /login2-data/leesangjun and /data-store1/leesangjun (Slurm side), and on gs15 under /SSD/actquant_rloop (plus exited
  aqrl_* containers you made) (scratch scripts, install logs, caches, one-off venvs, /tmp files of your jobs); write scratch work in
  experiments/<E>/results/tmp/ and remove it. Never create files in /login2-data/leesangjun itself. Keep only what the report
  cites; a venv a later call still needs is listed in report.md with its path and the condition to delete it.
- Disk: raw arrays and result files above ~50 MB go to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>/` (in the
  container `/SSD/SJ/actquant_rloop/<E>/`) with a pointer file in results/.
- Assets: Qwen3-8B 16K; the J archive `search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats` (10,520
  configs with J); verdict outputs per arm under `search/save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100`; logit
  passes under `search/save/logit/`; configs in `archs.csv` of each arm directory. Memory budgets 4.548 … 6.368 GiB
  (CHARTER §4), memory <= b is a hard bound for every arm (search/compute_mem.py).

## Charter limits
## 3. Scope / Non-goals
**In scope**
- New search metrics (benchmark-free no longer required, §2a 2026-12-09: they must reflect each benchmark's own mechanism). Each must be derived from a theory of how quantization error reaches the decisions that benchmarks score.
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
- Benchmark (verdict) data in calibration, metric design or selection. Verdict items may only JUDGE or serve as a labelled diagnosis. (§2a 2026-12-09: task-format inputs of a benchmark may be used; the items that judge a locked pick stay held out.)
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

## Directives for executors
- D-002 · 2026-12-02 · all · "Observation, Research Gap and Hypothesis are the MOST important part. Verify every gap against literature found in this session. Derive hypotheses from named observations + a stated theory, not post hoc from a losing cell."
- D-003 · 2026-12-02 · all · "Consider previous attempts (context/LEDGER.md, knowledge/graveyard.jsonl) and name the nearest previous attempt for every proposal. Part swaps, hybrids and allocation-matched configs were already done (Nov 4-18, Dec 1-2). Never again: the knapsack is a baseline only."
- D-004 · 2026-12-01 · all · "Never judge by the averaged score alone. Every rule names per-task results at every budget, generated tokens / output types, and a logit reading that can change the decision."
- D-005 · 2026-11-28 / 11-01 · all · "No J variants as new search metrics. No benchmark data in calibration or selection. No racing / partial-document scoring."
- D-006 · 2026-11-24 · all · "Stage-2 search budget is 50 x 200, no extension rounds. Memory is a hard upper bound (memory <= b) for every arm."
- D-008 · 2026-11-05 / 11-06 · all · "Start from a mathematical model of perturbation, propagation and task effect. Check related work before spending compute. No additivity / decomposition analyses. Stage 1 is not the default suspect: show allocation-level reach failure at a SIMILAR budget AND that allocation-matched configs lose, before blaming stage 1 (but never build knapsack-matched configs)."
- D-009 · 2026-12-02 · all · "Before ANY selector proposal: compute its retrospective upper bound inside its permitted candidate set (R14: the five independent arms' oracle loses by 1.01 / 0.92)."
- D-010 · 2026-12-02 · exec · "Smoke-test every new probe on one item before submitting (12-02: OOM + missing no_grad cost a run)."
- D-011 · 2026-12-02 · exec · Operations and security (as recorded): probes on L40S (QOS normal); benchmarks on A100-80GB / H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60); never RTXPro6000; 4 CPUs per GPU; no --time; never sacct, `scontrol write batch_script`, pkill -f / pgrep -f, find /; kill only exact PIDs; cancel only own job ids; ghost-container cleanup after scancel of a running docker job; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit a file used by a running job in place; LONGBENCH_MAXLEN=16384 on every LongBench run; commit only when the user asks.
- D-013 · 2026-12-03 · all · "GPUs are plentiful; use many Slurm GPUs in parallel. Budget 1500 GPU-h total, 64 GPU-h per experiment." (+ 12-03 02:30: the prospective verdict uses the task families that still have verified fresh items — json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150 — reported per task with tokens and logits, labelled 'fresh six-task'; LongBench-16K, msmarco, TREC only on the historical panel; success = positive lower bounds at 5.155 and 5.762 on the fresh six-task verdict plus no significant loss on the historical panel.)
- D-016 · 2026-12-07 · all · "slurm gpu 만 사용하고 계속 시도해봐" (Slurm-only part superseded by D-023)
- D-017 · 2026-12-07 · all · "왜 글고 L40S 만 대기하는 거임 A100-80GB H200 RTXPro6000 / L40S RTX6000ADA A6000 등도 묶어서 써도 되잖아"
- D-019 · 2026-12-07 · all · "그걸로 컨테이너 만들고 KV 캐시 구현해봐 필요하면 codex랑 같이 설계나 만든거 리뷰해도 됨"
- D-020 · 2026-12-07 · all · "추천으로 진행하고 코드 만들어, 그냥 트랜스포머 버전별로 나누든가 하든지"
- D-021 · 2026-12-07 · all · "HQQ 캐시는 애초에 작동안하는 거임 나중에 고려해도 됨"
- D-022 · 2026-12-07 · all · "@/login2-data/leesangjun 에서도 작업 마다 임시파일 같은거 지우도록"
- D-023 · 2026-12-08 · all · "GS15 GPU 0~8 및 slurm 사용하면서 진행해, 진행할 때마다 임시 파일들: gs15 @/SSD , slurm @/data-store1/leesangjun 등을 정리" (repeated with "slurm @/login2-data/leesangjun")
- D-025 · 2026-12-08 · all · "root 정리했으니 다시 도커 받아서 해" + "니가 만든거는 지우고"
- D-026 · 2026-12-08 · all · "아니 /login2-data/leesangjun 에 actquant tar 처럼 docker 만들고 그거 계속 쓰면 되잖아" then "아니다 알아서 해라"
- D-027 · 2026-12-08 · all · "도커는 최대한 새스택에 맞추는 방향으로 진행해"
- D-028 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해야함"
- D-029 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해서 long context 되는지 확인"
- D-030 · 2026-12-08 · all · "kivi 쓰면 그냥 sdpa 혹은 fa2만 쓴다고 생각하셈 그냥 attn 은 절대 안쓸거임"
- D-031 · 2026-12-08 · all · "추가로 기존 kivi kernel이 qwen2.5 에서 fake quant랑 차이가 좀 났거든? 커널쪽도 같이 건드려서 효율화 하셈 내기억으론 attn map 이 불안정해서 attn map 의 평균을 저장하면서 빼는 걸로 해결하려고 했었음"
- D-032 · 2026-12-08 · all · "그니까 packing과 kernel 을 가능하면 구현해봐"
- D-033 · 2026-12-08 · all · "gs14가 l40s 인데 커널 테스트 같은거만 gpu 자리나면 쓰셈 기본적으로는 gs15 위주로"
- D-034 · 2026-12-08 · all · "고쳐야지 당연히"
- D-036 · 2026-12-09 · all · "돌려도 됨" (reply to: check packed vs fake quant on the evaluation metrics: JSD, task accuracy, ranking of configurations)
- D-037 · 2026-12-09 · all · "2 3 4 비트를 확인하셈 pruning 도 가능하면 넣어서 하고"
- D-038 · 2026-12-09 · all · "3비트 패킹 hqq 참고해서 구현하면 안되나?"
- D-039 · 2026-12-09 · all · "그냥 컨테이너 하나만 쓰면 되잖아 왜"
- D-040 · 2026-12-09 · all · "slurm 이 점검이라 gs15 에서 진행할거임 정리 해봐" + "slurm 이 점검이라 gs15 aqrl_main docker 에서 진행할거임 정리 해봐"
- D-041 · 2026-12-09 · all · "docker container 만들라고 글고 왜 아직도 작업마다 도커 처만들고 있는데" + "docker 에 /NAS 랑 /SSD 연결 하라고"
- D-042 · 2026-12-09 · all · "/SSD/actquant_rloop 도 지우셈"
- D-043 · 2026-12-09 · all · "그니까 뭘 복사하고있었는데? 모델 같은 거는 SSD 에 받으라고"
- D-044 · 2026-12-09 · all · "다음부턴 컨테이너 만들떄 is sandbox 설정하셈 bypasspermission 쓰게"
- D-041 · 2026-12-09 · all · "slrum 에서 진행되던 @/NAS/SJ/actquant/search 를 여기서 진행, 1시간마다 진행상황 확인 및 템플릿 업데이트"
- D-045 · 2026-12-09 · all · "NAS 가 불안정하니 천천히 진행" + "최대한 빨리 진행해"
- D-047 · 2026-12-09 · all · "slurm 에서 진행하던 @/SSD/actquant/rloop 을 여기서 진행, 1시간 마다 progress 확인 및 템플릿 업데이트 확인, 기존 아이디어, gap 등 을 참고하고 새로운 걸 제안하여 GPU 놀리지 말고 계속 테스트 할것"
- D-051 · 2026-12-09 · all · "모델은 /SSD/huggingface 에 받으라고"
Executor: E-0098 exec_4 (fix: A6 SealKV calibration scoring fails on our GPUs). Experiment folder experiments/E-0098 (prereg LOCKED; read report.md "## exec_2" first; do not edit prereg.md / prereg.lock). Another executor (exec_3) may be editing freeze98.py for state rows: coordinate by editing only the A6 / seal code paths (score98 seal kind, seal98, third_party/sealkv_ref glue) and keep freeze98.py edits minimal and additive.

- D-064 · 2026-12-11 · all · "계속 진행하고 GS15 를 우선적으로 사용하고 A100-80GB, H200, H200 zt, B200, RTXPro6000 등을 위주로 사용하고 필요하면 50GB급 사용"

- D-055 (user 12-10): evaluation runs the PACKED KV kernels (real packed cache), never fake quant. Fake quant is allowed
  only as a test oracle (packed stored values == fake values), never as an evaluated row.
- D-070 (user 12-11): every generation runs at the largest batch that fits GPU memory; the same cap / buffer length
  across the arms of a comparison.


- D-055: evaluated rows run the PACKED paths only (code/packed98.py, engine97 / engine97pg with exec_7's Tmax fix);
  fake = test oracle only. D-070: largest batch that fits; same Tmax across the arms of one comparison.


- D-077 (user 12-12): every run uses packed storage + fused kernels + the largest batch, ACCURACY-GATED; speed is the
  priority after correctness.

- User 12-12: "최대한 성능 보장한채로 실험 시간을 줄일 방법을 찾으라고" — reduce wall time as much as possible while the
  results stay guaranteed. Here "guaranteed" = every arm's generated tokens are BITWISE identical to engine98g (the
  accepted engine of E-0098 exec_11 / E-0100 exec_4) on the acceptance items, so new runs can be mixed with existing rows.

- D-081 (user 12-12): "차이가 미세하게 나도 되니까 적당히 보장만 하고 최대한 실험 빠르게" — speed first; bitwise identity
  NOT required. Acceptance = (a) stored KV / state == codec oracle; (b) teacher-forced logits vs engine98g on the same
  inputs differ only slightly (report max / mean |dlogit| and top-1 agreement per row type); (c) a 100-item MATH smoke
  (cap 8K) accuracy within noise of engine98g (paired, report the interval) for U2 and S2. Within the new engine, batch
  results must not depend on batch composition beyond the same tolerance.

## GPUs
Free gs15 GPUs (< 1 GiB used at launch; ssh -F ~/.ssh/origin.conf gs02-gs15, docker exec aqrl_main, env code/env_x14.sh, push code
with a copy of x14.sh pointing to /SSD/actquant_rloop/work/e98k_code/code) and Slurm RTXPro6000 / H200 for tests (code/sjob.sh-style;
all acceptance cases of one comparison on one GPU type). Never touch E-0100 / E-0106 / E-0107 jobs; never edit engine98j.py or any file
they import while they run: build engine98k in NEW files (engine98k.py, gdn98k.py, state98k.py, packed98k.py, run100k.py).

## This call (user 12-12 23:5x "해봐": the PI's diagnosis of why experiments are slow, measured in exec_10 / exec_13)
Measured: at 128 rows a KV-only step (U2, engine98i) is 38.5 ms, an S2 (GGA+PW state, = E-0100 S5) step is 187.8 ms (~5x); the
exec_10 profile put ~60 % of S2 GPU time in the codec's elementwise mul / copy / add (decode + re-encode of every GDN layer's
[H, 128, 128] state per row per token). With 8 live rows a step still costs ~22 ms (360 tok/s vs 2,559 at 128 rows), so long-output
runs spend much of their wall in the tail; and MF x Tmax arenas cap a slice at 128 rows.
1. **Fused state codec (main goal).** In the one-token GDN recurrence (gdn98f._gdn1 path of engine98i), read the stored codes + scales
   (+ the PW queue) and dequantize inside the kernel instead of a separate decode pass; apply the update; re-encode only when the codec's
   own rule requires it (GGA+PW: when the pure-write window flushes; GGA@44 / bf16: every write, but fused into the same kernel). Keep
   the codec's numerics: stored codes / queue must equal the state98f codec oracle bitwise on the known items (as x11 / x13 known
   tests), or, if exact equality is impossible because of summation order, report the differing share and max code step and run the
   D-081 statistical acceptance (teacher-forced top-1 vs engine98j >= 98 %, 100-item 8K smoke within noise). Cover S2_GGA_PW (S5),
   S3_GGA44, BF16 (Sb), and the KV2 + S5 combination. Target: S5 step at 128 rows <= 1.5x the KV-only step.
2. **Tail.** Reduce the low-row floor: profile an 8-row step and remove what does not scale with rows (launches, per-layer small
   kernels, host syncs, sampler); and/or let a job keep its slice full by refilling from a larger item pool (several item sets per job)
   so few rows never run alone for long. Report tok/s at 128 / 32 / 8 rows before and after.
3. **Batch (if time allows).** Rows per slice above 128 (MF 192 / 256) where memory allows with packed KV + compressed state, or a
   paged arena; report the largest stable MF at cap 16,384 and the throughput gain.
4. Speed table: tok/s and projected wall for the E-0100 600-item cap-16K set per arm (R, K, K2, S5, K2S5) for engine98j vs engine98k,
   on RTXPro6000 (and H200 if run). Write "## exec_15" in experiments/E-0098/report.md: changed / new files, acceptance table, speed
   table, how to run (run100k.py). Do NOT launch production rows: the PI switches new experiments to engine98k after acceptance.
