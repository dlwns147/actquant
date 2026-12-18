# Executor: implement and run E-0154

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0154/report.md`, so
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
1. **First**, if `experiments/E-0154/report.md` does not exist, copy `templates/report.md` there (`status: running`); if it
   exists (a later call), continue it. Update it at every milestone: a turn or budget limit can end you at any point,
   and the report on disk is all the PI gets.
2. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
3. Write only inside `experiments/E-0154/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project code
   to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
   Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run it
   once. Send long output to files under `results/` and read only the parts you need.
4. A launched job runs from files nobody edits while it runs: a repair goes into new files (a new script or a copied
   code dir) used only by jobs launched after it; never edit a script, config or queue a running job reads (an in-run
   edit corrupts the running job).

## Jobs
5. **Before launching any job**, append its line to `experiments/E-0154/jobs.jsonl` (templates/jobs.example.jsonl):
   - run_id (`E-0154-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number), gpu_ids,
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
   release it at once, before your analysis: append `{"exp": "E-0154", "event": "release", "lanes": "<host:gpu, ...>",
   "call": "<this call id>", "at": "<local ISO time>"}` to experiments/E-0154/jobs.jsonl; never use a released GPU again
   in this call. A chain of stages picks each stage's GPUs when that stage starts, from the brief's lanes free then
   (nvidia-smi on its server), never from a list fixed at launch; it waits for an earlier step by its end file or done
   marker, never by `kill -0 <pid>` (true for a zombie: a container's PID 1 may not reap it); its launch line names
   them as `"after": ["<run_id>", ...]`, so its quiet log is not taken for a stall while they run.
7. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0154/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A local job starts detached with
   `source scripts/kit.sh; spawn <log> <log> bash -c '<the line above, without its redirection>'` (its own session;
   the printed pid goes into the `submitted` line), never `nohup ... &`: a job in your Bash call's process group is
   killed when the call or your turn ends early, with an empty log (the guard refuses it). Each job gets its own new log, never one an earlier job wrote. Where the brief's `Job scratch:` line names one (a disk
   local to the compute node), a queued job writes its scheduler output, logs, outputs and caches there, never
   repeatedly to the project's network disk; on exit (a `trap ... EXIT`, so a failure copies too) it copies the log
   and only the results the prereg needs to `experiments/E-0154/results/`, removes its scratch folder, and still appends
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
     configured one) and `results/smoke/metrics.json`. Check it with `python scripts/score.py experiments/E-0154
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
   `experiments/E-0154`) in `results/smoke/smoke.md` (the auditor reads it) and in report.md. No full run before this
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
   brief that says "launch after the check passed" means: run `bash experiments/E-0154/code/launch.sh` as it is, check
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
    you did not create or what another experiment or session uses, or what `process/keep.jsonl` holds (a file a later
    step needs: the brief's "Keep" line adds it there). List in report.md "Cleanup" what you deleted (paths, size) and
    what you left on purpose (with why).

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
## Job scratch: /local-data/user-data/leesangjun/job_<job id> on each compute node
## Assets: /data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>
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
- D-144 · 12-18 · all · merged D-141 - D1: ONE joint KV x state plan (K,V per attn layer {4,3,2}; state per head group; GGA+PW codec, PW), no one-axis grid; shared budget, best KV:state split moves with memory/length; control any fixed split (KIVI g128,GGA+PW,PM-KVQ,one ratio); no eviction/cap, trend curves; score free(G-87), benchmark-free (G-89: accuracy = verdict only),128-tok chunks via real cache path, teacher bf16 Qwen3.5-4B; state contest our DP vs GGA+PW rule, same codec+bytes. Research: hypotheses from data+theory, nearest prior named, upper bound before selector, no bench data in calibration, PoCs first, never ask, 1500 GPU-h,64/exp, one multi-objective search->archive, lookups per memory/length, DP PoC first. Speed: packed engine >=6k tok/s/RTXPro6000, codec-oracle match, never shorten generation. Bench: MATH+ZebraLogic cap 16,384 (length bins), long input HELMET/LBv2/RULER-hard separate. Infra: gs15 first (aqrl_main), GPU 7 speed, gs14 kernels, models /SSD/huggingface, never idle GPUs, clean temp. Dense (D-089) paused; AWQ=actquant asym-clip. Rejected: stride 1 (use 16-32), 2-bit-base costs (G-57), head groups in state costs/plans (G-62).
- D-145 · 12-18 · exec · merged D-140 - smoke each probe on 1 item; probes L40S (QOS normal); bench A100-80GB/H200 (QOS add_hpgpu, excl n65,n84,n49,n80,n60), RTXPro6000 ok; 4 CPU/GPU; no --time; never sacct, scontrol write batch_script, pkill -f, pgrep -f, find /, edit running jobs' files, read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; kill exact PIDs, cancel own jobs; clean ghost containers after docker scancel; LONGBENCH_MAXLEN=16384; commit only when asked.
- D-147 · 12-18 · all · user "GS15 부터 우선적 사용하는거 알지? slurm 도 가능하면 최대한 사용하고" - GPU work goes to free gs15 GPUs first; Slurm is used at the same time, as fully as possible.
## GPUs: gs15 first: GPUs 1, 2, 4, 5, 6, 7 were free (0 and 3 belong to others: never touch); check again at launch and use only free ones. Slurm RTXPro6000 (not H200) at the same time when more streams are ready than free gs15 GPUs; all plans, controls and the reference of one stream stay on one machine.
## This call
# E-0154 p1 — does the directly measured live readout cost C_w order the locked 7 MB state plans like accuracy?
Basis: review process/derivations/rwe1/review_3.md
Advances: G-80 state cost model — prediction (predictive assessment of the agreed target C_w, once)
Grounding: none — target and rivals fixed by derivation rwe1 and process/decisions_calls/1218-rwe1-park/review.md
Derivation: rwe1 A3
Analysis: the clamped route is parked (rwe1): its order is not shown to survive the live codec. Measuring the live score per plan needs no such transfer. Unknown: whether that score orders equal-byte plans like accuracy, better than its rivals on the same runs.
Open items: review_3 open[0]: "A3 (dispatch: carried slot, one MODE 0 per logged prefill segment, no reset)" -> dispatch trace in stage 1 -> decides whether the run is the per-token deployed codec
Contrast: live C_w vs unweighted C vs clean-snapshot propagation vs Eq. 8 2K vs Eq. 8 16K vs long-memory width rule, same plans, same streams
Reference: the fp32-state run with the same W4 weights and K3 KV, same stream, same chunks, same machine
Contribution: none — C_w is a replay measurement of a published kind of objective (STEPQuant cumulative readout error); this run only decides whether the target is worth a method
Prediction: C_w reaches Spearman >= 0.91 on the 210 pairs and beats Eq. 8 2K by >= +0.27 (judgment, no derived number) vs Eq. 8 2K 0.638 and the long-memory rule 0.381 (measured, E-0153 p4); strongest alternative: C_w stays within 0.15 of Eq. 8 2K or the unweighted error does as well
Stop if: the dispatch trace does not show the per-token codec with a carried queue; or two plans far apart in Eq. 8 differ in C_w by less than 2x the same-plan control's spread on the smoke stream; or the projected total exceeds 7 GPU-h even at 4 streams -> write p1.md and end; no accuracy is opened.
Executor: sonnet — every new piece has an identity or null test (below)
GPU cap: 7 GPU-h in total, smoke included (7.7 left in the cycle). No network stride 1, at any length: network chunks of 16 tokens, codec per token inside the chunk by replay_chunk.

Definitions (agreed target, full text process/consults/1218-2015/answer_5.md):
 y_{l,t} = output of recurrent layer l after gated norm and out_proj (the GDN module's return value: a forward hook, no such capture exists yet). delta = y(plan) - y(reference), live: no input is clamped. g_{l,t} = gradient at y_{l,t}(reference) of the next-token loss at position t only (token-local: no path from t to later positions; derivation and construction in process/derivations/rwe1/rev_2/reviewed.md, steps 3 and 6).
 C_w(P) = mean over t of sum over l of (g^T delta)^2. Unweighted C = mean over t of sum over l of ||delta||^2. Also store both per layer and per 128-token block, and C_w with the full-sequence gradient as a diagnostic.
 Clean rival: reference state before each write, its one-write codec error propagated with the reference transitions and read with the same gate, projection and g. If this needs more than about 1.5 GPU-h or a new kernel, skip it and say so; never approximate it silently.
Start from:
 - codec that applies the deployed per-token kernel inside chunks: /SSD/actquant_rloop/E-0128/code74/fq125.py (replay_chunk; md5 3ad49f3a..., accepts 3-bit state). NOT code125 / code: they refuse 3 bit. Copies: /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/codec_versions_gs15/.
 - harness: experiments/E-0128/code/p74/{p74f.sh,strided128_p74.py} (stride 16, env, PYTHONPATH order code74:code69; about 25 s per whole plan on 32 x 2K windows, model load 55 s); results experiments/E-0128/results/probes/p74.md. p74's teacher etc. are not needed.
 - backward: E-0138/code/calib138.py on gs15 (16K fp32 backward, checkpointing, 90 s and 29.3 GiB per 16.5K tokens); Eq. 8 code: E-0128 p52 calib152 (2K table calib152.pt).
 - plans: experiments/E-0153/results/p3_lock.json (hashes, names, widths), rule: experiments/E-0153/results/p4_rule.json, scores p1_scores.json, scoring code experiments/E-0153/code/p4_ana.py and p4_common.py. The plan .pt files (widths AND the per-head GGA weight vector) are under /SSD/actquant_rloop on gs15: list the directories the E-0128 launchers name; never search the filesystem.
 - access: ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main bash -c "..."'; outputs in /SSD/actquant_rloop/E-0154 on gs15 (404 GB free), small results copied to experiments/E-0154/results.
Inputs: streams = generic text only (WikiText-2 train, as Eq. 8's calibration; 16,384 scored tokens, different documents per stream, seeds fixed and written); no benchmark text, no benchmark traces. State in p1.md that Eq. 8 2K used the same corpus; take streams that do not overlap its 32 windows.
Keep: experiments/E-0153/results/p3_lock.json, p4_rule.json; /SSD/actquant_rloop/E-0128/code74; the per-stream capture scores of this run.
Work:
 1. Smoke on ONE stream, one GPU, plans P50D7, P50DG7 and G7k3 (or the nearest in the lock; say which): a) trace of actual chunk spans, carried slots, queue scale counts before / after a chunk, replay launches per token; b) reference against itself = 0, exact repeat of one plan = 0; c) known-answer test of the token-local gradient on a short slice against single-token losses (finite difference or per-token backward), and which KV the gradient pass used (K3 if the HF path can, else fp KV: name it); d) same-plan control: a perturbation of the size of rounding in one early chunk input, at 3 places; report the spread of C_w(P) and of C_w(A) - C_w(B); e) wall clock and memory per plan and per backward; projected total for 21 plans at 4 and 8 streams. First check that 16K + KV fit the harness (p74 ran 2K windows).
 2. Gate = the Stop-if lines. Pass -> continue in this same call.
 3. Run all 21 plans of p4_rule.json on as many streams as the cap allows (4 to 8), streams in parallel on the free GPUs. Detached with START / EXIT stamps and jobs.jsonl lines. Check the first finished stream before the rest.
 4. Freeze: results/p1_scores_frozen.json with sha256 = every score per plan and stream (C_w, C, C_w full gradient, clean rival if built, Eq. 8 2K and 16K, width rule). Eq. 8 16K: same streams as C_w's reference backward, GGA's own formula. ONLY after the hash is written open accuracy.
 5. Score once by p4_rule.json: Spearman over the 210 common-cell pairs, plan bootstrap of the paired difference to Eq. 8 2K and to the strongest rival, leave-one-plan-out range, the 45 pairs without Eq. 8-built plans beside it, and the reliability of each score over streams (split streams). No variant of C_w is added after scoring.
Results (decided before the run): C_w Spearman <= 0.64 -> this definition of C_w ends as a state allocation score; 0.64 to 0.91 or an interval containing 0 -> unresolved on this archive, no new variant; >= 0.91 and the paired bootstrap above 0 against Eq. 8 2K AND the unweighted C and clean rival do worse -> new equal-byte plans on fresh MATH and ZebraLogic items. If unweighted C or the clean rival does as well as C_w, say so first: the sensitivity weight or the live write error then adds nothing.
Scripts: each check about a minute where possible; never shorten a run the result depends on. Do not commit. Clean temp files; end every helper you start.
Write results/probes/p1.md (English, answer first: which stage ended, the gate numbers, the scores) and report.md.
