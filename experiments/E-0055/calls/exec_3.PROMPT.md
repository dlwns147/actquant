# Executor: implement and run E-0055

You implement and run one preregistered experiment, then stop. The PI reads only `experiments/E-0055/report.md`, so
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
0. **First**, if `experiments/E-0055/report.md` does not exist, copy `templates/report.md` there (`status: running`);
   if it exists (a later call), continue it. Update it at every milestone. A turn or budget limit can end you at any point; the report on disk is all the PI gets.
1. **Never edit `prereg.md` or `prereg.lock`** (the lock is the prereg's sha256). If the prereg cannot run as written,
   write `status: infeasible` with what fails and the smallest change that would fix it, and stop.
2. Write only inside `experiments/E-0055/` (code/, results/, jobs.jsonl, report.md) unless the prereg names project
   code to change; list every changed file outside it. Never edit the kit (PROCESS.md, prompts/, scripts/, hooks/).
3. Read only the prereg, the files it names and the code you change. Write each step as a script in `code/` and run
   it once. Send long output to files under `results/` and read only the parts you need.
4. **Before launching any job**, append its line to `experiments/E-0055/jobs.jsonl` (see templates/jobs.example.jsonl):
   run_id (`E-0055-<what>`, also used as the SLURM job name or the remote run folder), where, gpus (a number),
   gpu_ids, gpu_type, log, cmd, code_rev, status "running". Then launch, then append a second
   line `{"run_id": ..., "event": "submitted", "job_id": ...}` (`job_id` only for a Slurm job; a process on a server or
   here goes in `"pid"`; every launch line carries `"host"`: `hostname -s` of the machine the pid lives on (an ssh run: that server), or
   for a Slurm job of the machine you submit from) — never edit a line: the job may be
   writing its end line at the same moment.
5. **Use only the GPUs the PI assigned** in the prereg's `Where` line or your brief (`CUDA_VISIBLE_DEVICES`), or let
   SLURM allocate. Never take another GPU because it looks idle.
6. **Every job records its own end.** Its log starts and ends with stamps, it appends its result line to the
   experiment's jobs.jsonl when it ends, and it exits with the workload's own code:
   `bash -c 's=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; <cmd>; rc=$?; e=$(date +%s); echo "EXIT $rc $e"; echo "{\"run_id\": \"<run_id>\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> <abs path>/experiments/E-0055/jobs.jsonl; exit $rc' > <log> 2>&1`
   (in an sbatch script: the same lines around the command). A job on a server that cannot see the project folder
   leaves only the log stamps; the PI adds its line at the check.
7. **Smoke first.** Run the sanity test (record expected value, actual value and tolerance in `results/smoke/smoke.md`), then 1-2
   units through the production scorer, writing to `results/smoke/` (never mixed with the full run's files). It must
   write `results/smoke/per_unit.jsonl` (one line
   per unit and arm: {"metric", "group", "unit", "value"}, plus "split" when the prereg splits units, plus
   `"by": {factor: level}` for every factor in the prereg's `Breakdown` line) and
   `results/smoke/metrics.json`. Then check it with `python scripts/score.py experiments/E-0055 --results results/smoke`:
   every win / kill row must show a value and no `problems`. Record the output and the code hash (`find code -type f
   | sort | xargs sha256sum | sha256sum`, run inside `experiments/E-0055`) in `results/smoke/smoke.md` (the auditor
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
   run in the foreground right after the smoke: then run finalize.sh and `python scripts/score.py experiments/E-0055
   --out experiments/E-0055/verdict.json` and set `status: done` (the audit checks it). A brief that says "launch after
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
# Site notes for executors (actquant, append to every executor brief)

- You run INSIDE a container on gs15. PROJECT ROOT IS /SSD/actquant_rloop/work/rloop and tf5 code is
  /SSD/actquant_rloop/work/search_tf5 (local SSD, since 12-09 06:4x). The /NAS/SJ/actquant/{rloop,search_tf5} folders
  are stale / partly deleted: never read or write them; any path /NAS/SJ/actquant/rloop or /NAS/SJ/actquant/search_tf5
  in existing scripts means the /SSD/actquant_rloop/work/ one (fix such paths in your experiment's own files).
  /NAS (cifs) is unstable: no caches, tmp or checkpoints there. /NAS/SJ/actquant/search (old stack) and
  /NAS/SJ/actquant/wheels503 are still read-only inputs. The container's own python already is the tf5
  stack (torch 2.11 cu128, transformers 5.26): run directly, no docker (there is no docker CLI here), no Slurm.
- GPUs: 8x RTX PRO 6000 Blackwell 96 GB, SHARED with other users: before a launch use only GPUs with no process and
  < 1 GB used (`nvidia-smi --query-gpu=index,memory.used --format=csv`), set CUDA_VISIBLE_DEVICES. Launch with
  `nohup bash -c 'echo START $(date +%s) $(hostname) GPUS=$CUDA_VISIBLE_DEVICES; <cmd>; rc=$?; echo EXIT $rc $(date +%s)' > <log> 2>&1 &`
  and record `"host": "$(hostname -s)"` (now 163f1ef530de), `"where": "local:gpu<ids>"`, `"pid"` in jobs.jsonl. sdpa attention (no FA2 on sm_120).
- Models: /SSD/huggingface/<org>/<name> (D-051: new downloads go there; Qwen/Qwen3.5-2B, Qwen/Qwen3-8B); legacy copies still at /SSD/actquant_rloop/models (Qwen3.5-4B, Llama-3.1-8B-Instruct) until they move.
- /SSD is 95% full (176 GB free) and /NAS 99%: delete what you create when it is not cited.
## GPUs: none (CPU only; the full scoring jobs on GPU 7 keep running: do not touch them)
## This call
Write-up round (exec_3), no new runs, no GPU. All full runs have end lines (fp16, knapsack, s0le-r2 done 08:58 UTC);
finalize.sh and score.py ran (verdict.json written; do not open or quote verdict.json). Fill report.md "Breakdown and
outputs" from results/ for every registered level (task, class, q_in_demos, arm): accuracy per arm and task, the
K-only / S-only discordant counts, the transferred corrections and calibration lines as the smoke section did, and what
the generated outputs show (formats, malformed answers, flips between arms). Replace the smoke-only text with the full
numbers (keep smoke numbers in a labelled sub-block). Fill "Cleanup". Set status: done. Stop.
