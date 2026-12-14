# Executor: implement and run {E}

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/{E}/report.md`, so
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
**Probe call** (the call id is `pN`; there is no lock and no full run): rules 0, 7 and 8 (report.md, smoke,
launcher, finalize, `ready`) and the prereg's budget do not apply; stay within the brief's development units,
resources and cap. Measure only the fact the brief names, with the least code; write `results/probes/pN.md` (the fact,
the number, how it was measured, and a "Cleanup" list as in rule 13); never run evaluation units or report a result on
the question. End `pN.md` with `status: probed` (or `failed` and why).
0. **First**, if `experiments/{E}/report.md` does not exist, copy `templates/report.md` there (`status: running`);
   if it exists (a later call), continue it. Update it at every milestone. A turn or budget limit can end you at any point; the report on disk is all the PI gets.
1. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
2. Write only inside `experiments/{E}/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project
   code to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
3. A launched job runs from files nobody edits while it runs: a repair goes into new files (a new script or a
   copied code dir) used only by jobs launched after it; never edit a script, config or queue a running job reads
   (an in-run edit corrupts the running job). Before starting on a GPU, check with `watch.py --lanes` that it is ours
   and idle.
3a. Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run
   it once. Send long output to files under `results/` and read only the parts you need.
4. **Before launching any job**, append its line to `experiments/{E}/jobs.jsonl` (see templates/jobs.example.jsonl):
   run_id (`{E}-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number),
   gpu_ids, gpu_type, log, cmd, code_rev, status "running", and `eta`: the local time its result is expected
   (`"2026-12-14T21:30"`, from the smoke's time per unit, the queue wait and the finalize step). A shared artifact a comparison
   depends on (a built model, index, cache) is built once; each launch line that uses it carries `artifact_digest`
   and `build_host_type`, checked before use; stop on an unexpected digest change. A rebuild on another machine type
   is a separate preregistered arm (a planned build-variation test names each build). Then launch, then append a second
   line `{"run_id": ..., "event": "submitted", "job_id": ...}` (`job_id` only for a Slurm job; a process on a server or
   here goes in `"pid"`; every launch line carries `"host"`: `hostname -s` of the machine the pid lives on (an ssh run: that server), or
   for a Slurm job of the machine you submit from) — never edit a line: the job may be
   writing its end line at the same moment. When the expected time changes (queue wait, a slower rate in the log),
   append `{"run_id": ..., "event": "eta", "eta": ..., "why": ...}`; the last eta counts.
5. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle.
6. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/{E}/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A job on a server that cannot see the project folder
   leaves only the log stamps; the PI adds its line at the check.
7. **Smoke first**, after writing `code/launch.sh` and `code/finalize.sh` (rule 8), from its own `code/smoke.sh` (never
   through launch.sh, which the kit guard refuses before the lock and the launch check): the smoke runs the decision cases
   through that finalize.sh (one foreground command runs the sanity case, the production-scored units and the decision cases
   and saves every output; on failure report the first failed step, expected vs actual, exit code and evidence path).
   Write `results/smoke/manifest.md`: for each registered quantity and win / kill row, the file:line of the function
   that computes it, the scorer, units, split and the smoke rows that carry it; the launch commands and the loaded
   configuration files. The launch check and the audit start from it. Run the sanity test (record expected value, actual value and tolerance in `results/smoke/smoke.md`), then 1-2
   units through the production scorer, writing to `results/smoke/` (never mixed with the full run's files). It must
   write `results/smoke/per_unit.jsonl` (one line
   per unit and arm: {"metric", "group", "unit", "value"}, plus "split" when the prereg splits units, plus
   `"by": {factor: level}` for every factor in the prereg's `Breakdown` line, plus `"ran_on"` when the prereg's
   `Runs on` names a target: the value the runtime reports at run time, never the configured one) and
   `results/smoke/metrics.json`. Then check it with `python scripts/score.py experiments/{E} --results results/smoke`:
   every win / kill row must show a value and no `problems`. Record the output and the code hash (`find code -type f
   | sort | xargs sha256sum | sha256sum`, run inside `experiments/{E}`) in `results/smoke/smoke.md` (the auditor
   reads it) and in report.md. **Reference match**: for every distinct arm, run one unit
   through the unmodified released implementation (or the suite's reference path) on the same backend next to ours,
   and record in smoke.md for both: token ids of the rendered input, model revision, dtype / precision, stored bytes
   per value against the budget, scorer output, and the runtime that served it; a mismatch is fixed before the full
   run. Add a **known-answer contrast** to smoke.md: one case where the arms' values differ
   by a known amount, and the registered difference computed from it (its sign and size as the prereg's formula
   predicts). Run the review's decision cases (the prereg's round-1 counterexample cases) through the same
   finalize.sh and score.py that authorize the full-run action, including a missing or partial arm where it changes
   the action; record expected and actual decisions in smoke.md. No full run before this passes on the current code; change
   the code afterwards and you smoke again. If the smoke job waits in a
   queue for more than a few minutes or will not finish within ~20 minutes, do not wait: set report.md
   `status: smoke_pending` with its run id and end. A smoke that is running and will end sooner: wait for it in the
   foreground (`while ! grep -q '^EXIT' <log>; do sleep 60; done` under `timeout 600`, repeated), then check it.
   Wait with that one blocking loop, never with repeated short looks at the same log (each look is a paid turn); after
   it, read only the end lines and the smoke files.
8. **Hand over for the pre-launch check, then stop.** `code/launch.sh` (launches exactly the registered arms /
   seeds / shards, never more, as separate detached jobs with their jobs.jsonl lines, rules 4-6) and `code/finalize.sh`
   (turns the raw outputs into the complete per_unit.jsonl and, when it succeeds, writes `results/finalize.done`
   listing the run ids it used) are written before the smoke (rule 7); check that both are the smoked versions (the
   code hash in smoke.md), set report.md `status: ready` with the code hash, and end. The PI has the code
   checked against the prereg and launches it (or starts a fix round). A brief that says "launch after
   the check passed" means: run `bash experiments/{E}/code/launch.sh` as it is, check each job started, set `status: running` with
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
   every other background process you start ends before your call ends. Heavy CPU, memory or disk work (long
   analyses, scans of large folders, model or dataset downloads, mass deletes, loading a model) runs where the site
   notes say (a compute node or the GPU server), not on the machine you run on: it is shared, and each user's memory
   there may be capped. Stop a process by its exact pid, never by pattern (`pkill -f`, `killall`).

13. **Clean up before you end** (every call, whatever its status): delete what you created that nothing will read
   again — temporary files and folders, caches and environments you made for this call, scratch outputs, smoke
   leftovers the report does not cite, copies of code or data on other servers, downloaded files only this call
   used, background processes no longer needed. Keep everything the audit and the report need (code/, results/ incl. smoke.md, per_unit.jsonl,
   outputs.jsonl, logs, jobs.jsonl) and anything a still-running job uses. Never delete what you did not create
   or what another experiment or session uses. List in report.md "Cleanup" what you deleted (paths, size) and
   what you left on purpose (with why).

Your final message: one line (the status and the report path).
