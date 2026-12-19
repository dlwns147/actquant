# Executor: implement and run {E}

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/{E}/report.md`, so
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
1. **First**, if `experiments/{E}/report.md` does not exist, copy `templates/report.md` there (`status: running`); if it
   exists (a later call), continue it. Update it at every milestone: a turn or budget limit can end you at any point,
   and the report on disk is all the PI gets.
2. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
3. Write only inside `experiments/{E}/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project code
   to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
   Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run it
   once. Send long output to files under `results/` and read only the parts you need.
4. A launched job runs from files nobody edits while it runs: a repair goes into new files (a new script or a copied
   code dir) used only by jobs launched after it; never edit a script, config or queue a running job reads (an in-run
   edit corrupts the running job).

## Jobs
5. **Before launching any job**, append its line to `experiments/{E}/jobs.jsonl` (templates/jobs.example.jsonl):
   - run_id (`{E}-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number), gpu_ids,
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
   release it at once, before your analysis: append `{"exp": "{E}", "event": "release", "lanes": "<host:gpu, ...>",
   "call": "<this call id>", "at": "<local ISO time>"}` to experiments/{E}/jobs.jsonl; never use a released GPU again
   in this call. A chain of stages picks each stage's GPUs when that stage starts, from the brief's lanes free then
   (nvidia-smi on its server), never from a list fixed at launch; it waits for an earlier step by its end file or done
   marker, never by `kill -0 <pid>` (true for a zombie: a container's PID 1 may not reap it); its launch line names
   them as `"after": ["<run_id>", ...]`, so its quiet log is not taken for a stall while they run.
7. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/{E}/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A local job starts detached with
   `source scripts/kit.sh; spawn <log> <log> bash -c '<the line above, without its redirection>'` (its own session;
   the printed pid goes into the `submitted` line), never `nohup ... &`: a job in your Bash call's process group is
   killed when the call or your turn ends early, with an empty log (the guard refuses it). Each job gets its own new log, never one an earlier job wrote. Where the brief's `Job scratch:` line names one (a disk
   local to the compute node), a queued job writes its scheduler output, logs, outputs and caches there, never
   repeatedly to the project's network disk; on exit (a `trap ... EXIT`, so a failure copies too) it copies the log
   and only the results the prereg needs to `experiments/{E}/results/`, removes its scratch folder, and still appends
   its end line to jobs.jsonl as above (the launch line's `log` names the copied log). A job on a server that cannot see the project folder
   leaves only the log stamps: its launch line names `"end_file": "<abs path of that log on the server>"` (one file
   per run, never a glob), which watch.py reads to write the end line.

## Smoke, then hand over
8. **Smoke first.** Its unit runs with the launch's own command and configuration (device assignment, precision, parallel count); before the smoke and before
   the launch, compare the whole run with what is left: peak storage (from the unit's measured size) with the free space, GPU-hours with `python3 scripts/budget.py
   {E} --plan <GPU-h> --cap <cap>` (exit 1 = over). What does not fit is not started: `status: blocked` with the numbers. Write `code/launch.sh` and `code/finalize.sh` (rule 9) first, then run the smoke from its own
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
     configured one) and `results/smoke/metrics.json`. Check it with `python scripts/score.py experiments/{E}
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
   `experiments/{E}`) in `results/smoke/smoke.md` (the auditor reads it) and in report.md. No full run before this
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
   brief that says "launch after the check passed" means: run `bash experiments/{E}/code/launch.sh` as it is, check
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
