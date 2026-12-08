#!/bin/bash
# status.sh <E> [<run_id>] — one ssh call: state, exit code file and the last log lines of a run (without run_id: every
# run of the experiment). A run lives either in aqrl_main (E-0052: pid in runs/<run_id>.pid, live processes found by
# AQRL_EXP / AQRL_RUN in their environment) or in an old per-run container aqrl_<E>_<run_id> (E-0050 / E-0051, tf4).
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: status.sh <E> [run_id]}; check_exp "$E"; RID=${2:-}
D=$GS15_ROOT/$E
if [ -n "$RID" ]; then
  gs15 bash -s <<EOF
if docker inspect aqrl_${E}_${RID} > /dev/null 2>&1; then
  echo "container aqrl_${E}_${RID}: \$(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}} started={{.State.StartedAt}} finished={{.State.FinishedAt}}' aqrl_${E}_${RID})"
elif [ -f $D/runs/$RID.pid ] || [ -f $D/runs/$RID.launch ]; then
  n=\$(docker exec -i -u $GS15_UIDGID $GS15_MAIN python3 - list $E $RID 2>/dev/null <<'PY' | wc -l
$MAINPS_PY
PY
)
  st=exited; [ "\$n" -gt 0 ] && st=running
  echo "$GS15_MAIN run $RID: \$st (pid \$(cat $D/runs/$RID.pid 2>/dev/null || echo none), \$n live processes)"
  [ -s $D/runs/$RID.launch.log ] && { echo '--- launch log'; tail -n 5 $D/runs/$RID.launch.log; }
else
  echo "no container aqrl_${E}_${RID} and no run $RID in $GS15_MAIN"
fi
echo "rc file: \$(cat $D/runs/$RID.rc 2>/dev/null || echo none)"
echo '--- log tail'; tail -n ${TAIL:-8} $D/nas/actquant/rloop/experiments/$E/results/logs/$RID.log 2>/dev/null || echo 'no log'
EOF
else
  gs15 bash -s <<EOF
docker ps -a --filter name=^aqrl_${E}_ --format '{{.Names}} {{.Status}}'
live=\$(docker exec -i -u $GS15_UIDGID $GS15_MAIN python3 - list $E 2>/dev/null <<'PY'
$MAINPS_PY
PY
)
for f in $D/runs/*.pid; do [ -f "\$f" ] || continue; r=\$(basename \$f .pid)
  n=\$(echo "\$live" | awk -v r=\$r '\$2 == r' | wc -l); st=exited; [ \$n -gt 0 ] && st=running
  echo "$GS15_MAIN \$r \$st pid \$(cat \$f) (\$n live processes)"; done
for f in $D/runs/*.rc; do [ -f "\$f" ] && echo "\$(basename \$f .rc) rc \$(cat \$f)"; done
du -sh $D 2>/dev/null
EOF
fi
