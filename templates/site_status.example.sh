#!/bin/bash
# Copy to process/site_status.<site>.sh (one per machine the project runs on; watch.py runs this machine's, else process/site_status.sh) and fill in the project's servers (scripts/watch.py runs it every minute, from the
# project root, with a 120 s limit). It decides nothing: it prints one line per condition, and nothing when all is
# well. Kinds the watcher knows:
#   idle <lane>              one of OUR GPU lanes has no job, or the job on it uses no GPU (hung)
#   end <run_id> <evidence>  a remote run wrote its EXIT stamp (or its process is gone) but jobs.jsonl has no end line
#   stall <what>             anything else that is stuck
# Never list GPUs that are not ours (CHARTER / CLAUDE.md site field).
# Remote checks reuse one ssh connection per server (ControlMaster; the kit adds it to ~/.ssh configs): a fresh
# multi-hop connection per poll was what loaded the login node on 12-07, not the polling itself.
OURS="server-a:4 server-a:5"            # host:gpu lanes that belong to this project
for lane in $OURS; do
  h=${lane%%:*}; g=${lane#*:}
  u=$(timeout 20 ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm/%C -o ControlPersist=30m "$h" "nvidia-smi -i $g --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits" 2>/dev/null) || continue
  util=${u%%,*}; mem=${u##*, }
  [ "${util:-0}" -lt 5 ] && [ "${mem:-0}" -lt 1000 ] && echo "idle $lane (no job)"
  [ "${util:-0}" -lt 5 ] && [ "${mem:-0}" -ge 1000 ] && echo "idle $lane (memory held, 0% use: hung?)"
done
# Shared queue (Slurm): our jobs queued + running vs the limit in sites.md "Shared queue:"; free slots are idle lanes.
# for qn in "p1 4" "p2 2"; do set -- $qn; k=$(squeue -h -u "$USER" -p "$1" 2>/dev/null | wc -l)
#   [ "$k" -lt "$2" ] && echo "idle shared:$1 ($k of $2)"; done
# Storage: a full disk or user quota makes every job and record write fail (12-07: the home quota hit its limit and
# the kit's own inbox could not write). Warn before it is full (here: the user quota of the project's filesystem).
q=$(quota -w 2>/dev/null | awk 'NR>2 && $3+0>0 {u=$2; l=$3; gsub(/[^0-9]/,"",u); gsub(/[^0-9]/,"",l); if (u/l > 0.9) printf "%s %.0f%%\n", $1, 100*u/l}')
[ -n "$q" ] && echo "stall storage quota over 90%: $q"
# Remote runs still open in jobs.jsonl whose log shows an EXIT stamp (logs on a server the login node cannot read):
# python3 - <<'PY' ... read experiments/*/jobs.jsonl, for each open run with where "ssh:<host>", ssh grep '^EXIT' <log>,
# print "end <run_id> EXIT <rc>" ... PY
exit 0
