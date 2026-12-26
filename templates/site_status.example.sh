#!/bin/bash
# Copy to process/site_status.<site>.sh (one per machine the project runs on; watch.py runs this machine's, else process/site_status.sh) and fill in the project's servers (scripts/watch.py runs it at every hourly check, from the
# project root, with a 120 s limit). It decides nothing: it prints one line per condition, and nothing when all is
# well.
# Kinds the watcher knows:
#   busy <lane>, idle <lane>  a queue's allowance in use, or slots of it free (below); our own servers' cards are not looked at here:
#                            scripts/gpus.py does it from the `First GPUs:` lines of process/sites.md
#   end <run_id> <evidence>  a remote run wrote its EXIT stamp (or its process is gone) but jobs.jsonl has no end line;
#                            `end <run_id> EXIT <rc> at <epoch> ...` lets watch.py --reconcile write the end line from it
#   stall <what>             anything else that is stuck
# Remote checks reuse one ssh connection per server (ControlMaster; the kit adds it to ~/.ssh configs): a fresh
# multi-hop login per poll overloads a login node.
# Shared queue (Slurm): our jobs queued + running vs the limit in sites.md "Shared queue:"; free slots are idle lanes.
# for qn in "p1 4" "p2 2"; do set -- $qn; k=$(squeue -h -u "$USER" -p "$1" 2>/dev/null | wc -l)
#   [ "$k" -lt "$2" ] && echo "idle shared:$1 ($k of $2)"; done
# Storage: a full disk or user quota makes every job and record write fail. Warn before it is full (here: the user quota of the project's filesystem).
q=$(quota -w 2>/dev/null | awk 'NR>2 && $3+0>0 {u=$2; l=$3; gsub(/[^0-9]/,"",u); gsub(/[^0-9]/,"",l); if (u/l > 0.9) printf "%s %.0f%%\n", $1, 100*u/l}')
[ -n "$q" ] && echo "stall storage quota over 90%: $q"
# Ends of ssh runs need nothing here: watch.py reads each open run's `end_file` on its server (sites.md "Ssh <host>:").
exit 0
