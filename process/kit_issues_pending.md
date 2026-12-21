# Kit issues not yet sent (issue.py hangs in this container)

## packet.py crashes on a symlink to a directory (12-09)
scripts/packet.py crashes (IsADirectoryError in shutil.copy2) when a folder it copies contains a symlink to a directory
(experiments/E/results/smoke/obj_v2/menu -> ../../menu, a symlink the executor made to reuse outputs). Evidence: two
launch-check packets for one experiment failed at build() line 64 until each symlink name was passed with --exclude.
Smallest fix: in build(), for a symlink that resolves to a directory, either copy the tree (copytree of the resolved
path, under the size limits) or skip it and print "skipped symlinked dir <path>"; never crash.

## score.py: one-aggregate-unit decision rows and count-based kills (12-09)
A prereg whose decision rows are single aggregate statistics (bootstrap bounds over events, unit "all") is flagged
"one-unit row" on the full-results path -> invalid; with zero events the bound rows are undefined and a registered
count-based kill becomes hold. Evidence: E-0044 exec_7 report. Smallest fix: allow a registered aggregate unit
(prereg `unit: aggregate`), and let a complete count-based kill row stand when other rows are undefined.

## claude -p executor processes stay alive after their result line (12-09)
Four `ex` calls wrote their final "result" event and kept running (pid alive 20+ min), so watch.py woke them as
stalled. Smallest fix: ex/cresult or watch.py treat a stream whose last event is type "result" as ended (and kill the pid).
- score.py value for paired binary rows subtracts separately rounded means (0.55-0.40 = 0.15000000000000002 passes a strict > 0.15 row): sum within-pair differences first (E-0056 launch_1 issue 2).
- (12-09) site/kit: detached-job chaining with 'while kill -0 PID' hangs forever when PID 1 does not reap (docker 'sleep infinity'); watch.py / executor rule 6 could say: chain on the end line in jobs.jsonl, not on a pid.
- (12-09 12:15) watch.py flags a run 'stalled' after 30 min of unchanged log even when the process is alive and its GPU busy; long-generation jobs that log once per batch (E-0066, 32K steps) wake the PI every check. Suggest: treat a run whose pid is alive (non-zombie) and whose GPU utilization > 50% as running, or accept a per-run expected log interval in jobs.jsonl.
- 12-21 15:56 hourly 'inbox' part (issue.py list, 60 s) and record push time out intermittently: from the login host 2 of 5 'ssh -T git@github.com' hang >60 s, the rest answer in 1-5 s (github.com 20.200.245.247); issue.py list alone 2 s / 2 s / 114 s. Network-side, not project code. Suggest ssh ConnectTimeout + one retry in issue.py _git / hourly part, so a hung connection costs ~10 s instead of the whole part.
