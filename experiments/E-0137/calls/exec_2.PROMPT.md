# Executor: implement and run E-0137

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0137/report.md`, so
everything else goes to files. Run every command from the project root.

**You run as one non-interactive turn.** When you end, your process exits and nothing re-invokes you: a background
task, poller or monitor you start to "notify you later" is never read (background Bash calls are refused). Every
result you need in this call is waited for in the foreground (a sleep loop, each command <= 10 minutes, up to ~20
minutes in all); anything longer is a detached job (rules 5-7) handed over in report.md (status, run ids), then you
end.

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
in rule 16. Never run evaluation units. Two kinds of brief:
- a **prepare-only** brief ("prepare only; no launch"): write and smoke the code, put the exact launch command(s),
  GPUs needed and expected time under "Launch" in `results/probes/pN.md`, and start nothing on GPUs beyond the smoke;
- a **fact probe** names its facts (a count, a dtype, a cost) and the follow-up for each possible answer: measure
  each, and its follow-up when the answer calls for it; report no result on the question;
- a **First test** names a contrast with its control arms: run exactly those arms on the named development units and
  report each arm's numbers per unit and level, and every comparison you made and the units you looked at; the PI
  applies the brief's go / retire / in-between rule.
End `pN.md` with `status: probed` (or `failed` and why).

## Files and edits
1. **First**, if `experiments/E-0137/report.md` does not exist, copy `templates/report.md` there (`status: running`); if it
   exists (a later call), continue it. Update it at every milestone: a turn or budget limit can end you at any point,
   and the report on disk is all the PI gets.
2. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
3. Write only inside `experiments/E-0137/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project code
   to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
   Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run it
   once. Send long output to files under `results/` and read only the parts you need.
4. A launched job runs from files nobody edits while it runs: a repair goes into new files (a new script or a copied
   code dir) used only by jobs launched after it; never edit a script, config or queue a running job reads (an in-run
   edit corrupts the running job).

## Jobs
5. **Before launching any job**, append its line to `experiments/E-0137/jobs.jsonl` (templates/jobs.example.jsonl):
   - run_id (`E-0137-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number), gpu_ids,
     gpu_type, log, cmd, code_rev, status "running", `"host"` (`hostname -s` of the machine the pid lives on: an ssh
     run's server; for a Slurm job, the machine you submit from), and `eta`: the local time its result is expected
     (`"2026-12-14T21:30"`, from the smoke's time per unit, the queue wait and the finalize step);
   - a shared artifact a comparison depends on (a built model, index, cache) is built once; each launch line that uses
     it carries `artifact_digest` and `build_host_type`, checked before use; stop on an unexpected digest change. A
     rebuild on another machine type is a separate preregistered arm (a planned build-variation test names each build);
   - then launch, then append `{"run_id": ..., "event": "submitted", "job_id": ...}` (`job_id` for a Slurm job, `"pid"`
     for a process on a server or here). Never edit a line: the job may be writing its end line at the same moment;
   - when the expected time changes (queue wait, a slower rate in the log), append `{"run_id": ..., "event": "eta",
     "eta": ..., "why": ...}`; the last eta counts.
6. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle; before starting on one, check with `watch.py --lanes`
   that it is ours and idle. When the last run you planned on an assigned GPU (or shared slot) in this call has ended,
   release it at once, before your analysis: append `{"exp": "E-0137", "event": "release", "lanes": "<host:gpu, ...>",
   "call": "<this call id>", "at": "<local ISO time>"}` to experiments/E-0137/jobs.jsonl; never use a released GPU again
   in this call.
7. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0137/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A job on a server that cannot see the project folder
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
     configured one) and `results/smoke/metrics.json`. Check it with `python scripts/score.py experiments/E-0137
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
   `experiments/E-0137`) in `results/smoke/smoke.md` (the auditor reads it) and in report.md. No full run before this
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
   brief that says "launch after the check passed" means: run `bash experiments/E-0137/code/launch.sh` as it is, check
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
    scans of large folders, model or dataset downloads, mass deletes, loading a model) runs where the site notes say (a
    compute node or the GPU server), not on the machine you run on: it is shared, and each user's memory there may be
    capped. Stop a process by its exact pid, never by pattern (`pkill -f`, `killall`).
16. **Clean up before you end** (every call, whatever its status): delete what you created that nothing will read
    again: temporary files and folders, caches and environments you made for this call, scratch outputs, smoke
    leftovers the report does not cite, copies of code or data on other servers, downloaded files only this call used,
    background processes no longer needed. Keep everything the audit and the report need (code/, results/ incl.
    smoke.md, per_unit.jsonl, outputs.jsonl, logs, jobs.jsonl) and anything a still-running job uses. Never delete what
    you did not create or what another experiment or session uses. List in report.md "Cleanup" what you deleted
    (paths, size) and what you left on purpose (with why).

Your final message: one line (the status and the report path).

## Site notes
# Site notes for executors (actquant, append to every executor brief)

- SPEED RULE (D-077, user 12-12): every run uses the fastest ACCEPTED path: packed KV / state / W4 storage with fused kernels, CUDA graphs, and the largest batch that fits (D-070); a path is accepted only after stored == codec oracle, B1 vs max-B and short vs full Tmax token-identical, and accuracy-equivalent to the reference. Report tok/s and peak per run; a slow path is a defect to fix (E-0098 exec_10 fast hybrid engine).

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
- (Proposal rule, PROCESS.md) Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the field believes or does. A method is not a tweak when its design follows from an established mechanism or a published failure and it is tested against the strongest existing method at matched cost.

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
- Cycle: 4 h (wall clock, submission to scored rows; longer studies staged, smallest decisive slice first)
- Compute: SLURM.
  - Probes: L40S, QOS normal. The actquant docker image does NOT run on RTXPro6000.
  - Benchmarks: A100-80GB or H200, QOS add_hpgpu. Same GPU type within any comparison.
  - The queues are congested (hundreds pending), so expect hours of waiting.
- GPUs are plentiful (PI, 12-03): many Slurm GPUs may be used at once.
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
- D-126 · 2026-12-15 · all · merged D-125, D-116 (verbatim: Retired) — D1: every plan = ONE joint KV x state allocation (K and V separate per attention layer {4,3,2}; state per head group, GGA+PW codec with PW); never a one-axis grid; claim = one shared budget, best KV:state split moves with memory and output length, control = any fixed split (KIVI g128, GGA+PW, PM-KVQ, one ratio); no eviction / hard cap now, trend curves; proxy = JSD by 128-token chunked forward through the real cache path, teacher = original bf16 Qwen3.5-4B; state contest = our DP vs GGA+PW rule, same codec and bytes. Research: hypotheses from observations + theory, nearest prior named, upper bound before selector, no bench data in calibration, PoCs before baselines, never ask; 1500 GPU-h, 64/exp; one multi-objective search -> archive, lookups per memory/length, DP PoC first. Speed: packed engine >= 6,000 tok/s per RTX PRO 6000, codec-oracle match, never shorten generation. Bench: MATH + ZebraLogic cap 16,384 (length bins); long input HELMET/LBv2/RULER-hard separate. Infra: gs15 first in aqrl_main, Slurm pools, GPU 7 speed lane, gs14 kernels, models in /SSD/huggingface, never idle GPUs, clean temp files. Dense (D-089) paused; AWQ = actquant asym-clip.
- D-113 · 2026-12-15 · exec · merged D-010, D-011 — smoke every probe on one item; probes L40S (QOS normal); benchmarks A100-80GB/H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60), RTXPro6000 ok (D-064); 4 CPUs/GPU; no --time; never sacct, scontrol write batch_script, pkill -f, pgrep -f, find /; kill exact PIDs, cancel own jobs; ghost-container cleanup after scancel of docker job; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit running jobs' files; LONGBENCH_MAXLEN=16384; commit only when asked.
## GPUs: gs15 0, 1, 2, 5, 7 (each checked at 0 MiB right before launch; GPU 4 frees ~02:00 — use it too once at 0 MiB; never 3, 6)
## This call
Executor: sonnet — fix round after the pre-launch check (launch_1.md, 6 issues) and prereg revision 3 (review_3, fixcheck_3; prereg.lock is new, read prereg.md again in full).
Task: fix every launch_1.md issue as the locked prereg now states it, re-smoke, stop at status `ready` (the PI re-runs the launch check and launches).
Start from:
- launch_1.md (the six issues, each with a fix) and the current code/ (e137acc.sh, analyze137.py, finalize.sh, decision_cases.py, smoke.sh, launch.sh).
- Issue 1 (memory gate, prereg "Lock and measure"): packed engine of E-0126 (experiments/E-0126/code/arms126.py, state plans via E126_SPLAN, engine98y; how p11 ran it: experiments/E-0126/calls/exec_p11.PROMPT.md and its report). For each arm (D93 plan_K3D93.pt, G93 plan_G20.pt, K3 g128 KV) run ONE 2,048-token request, verify and record the loaded plan path + sha256, resident state dtype and every persistent buffer (PW queues) with bytes, and the arena bytes; write results/smoke/arena.json {arm: {arena_bytes_2048, kv_bytes_per_token, plan_sha256, state_dtype, buffers}}. analyze137.py reads arena.json (path argument), computes gating peak per row = arena_2048 + (n_in + n_gen - 2048) x kv_bytes_per_token, gates on the per-arm mean (D <= 96 MB, G >= D - 3 MB), else 'unconfirmed (memory)'; it also fills ledger_peak per row (sched121 ledger as experiments/E-0128/code/ana_p12.py) as the report column (it is null in the smoke now) and reports dev-to-held-out peak errors.
- Issue 2: add a same-input reference row per arm: rerun 2 of the E-0128 p12 items (fresh120_p12.json, any 2, seed 0, cap 16384) through the E-0137 worker for D93 and G93 and compare per item with the existing pu_DK93 / pu_G20 rows in gs15 /SSD/actquant_rloop/E-0132/acc12/ (answer, n_gen, value, stored bytes); also one scored contrast through the production path (analyze137 -> finalize) on those rows.
- Issue 3: finalize.sh runs analyze137.py and writes results/verdict_record.json; decision_cases.py runs every case through finalize.sh (not analyze137 directly) and checks expected == actual. scripts/score.py has no predictions block for this prereg: state that in the report; verdict_record.json is the registered verdict of record (prereg "Verdict of record").
- Issue 4: launch.sh covers stage 1 only, as the prereg now says (stage 2 and secondary arms launch separately after stage 1); write that in results/smoke/manifest.md, no new paths.
- Issue 5: Suite line is in the prereg now; nothing to do.
- Issue 6: fix the bin labels in results/smoke/smoke.md (algebra|1013 = 2-4K, precalculus|631 = 12-16K).
- Then update code/launch.sh if the worker or analyzer changed (do NOT run it), recompute the code sha256, status `ready`.
Budget <= 2 GPU-h (smoke + arena + 2-item reference only). GPUs: check 0 MiB right before each launch. Korean section in report.md.
