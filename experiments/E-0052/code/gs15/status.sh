#!/bin/bash
# status.sh <E> [<run_id>] — state, exit code and the last log lines of a gs15 run (without run_id: every run of the
# experiment). Works from the cluster and from inside aqrl_main.
#   aqrl_main runs (E-0052 on): live processes found by AQRL_EXP / AQRL_RUN in their environment; .pid / .rc / .log in
#     gs15:/NAS/SJ/actquant/rloop/experiments/<E>/results/logs/.
#   legacy per-run containers aqrl_<E>_<run_id> (E-0050 / E-0051): container state (cluster side only: there is no docker
#     inside aqrl_main), runs/<run_id>.rc and the log under /SSD/actquant_rloop/<E>/.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: status.sh <E> [run_id]}; check_exp "$E"; RID=${2:-}
L=$(logdir "$E"); D=$GS15_ROOT/$E; LL=$D/nas/actquant/rloop/experiments/$E/results/logs
if [ "$GS15_IN_MAIN" != 1 ]; then   # legacy containers: state from the host
  if [ -n "$RID" ]; then
    onhost <<EOF
docker inspect aqrl_${E}_${RID} > /dev/null 2>&1 && echo "legacy container aqrl_${E}_${RID}: \$(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}} started={{.State.StartedAt}} finished={{.State.FinishedAt}}' aqrl_${E}_${RID})"
true
EOF
  else
    onhost <<EOF
docker ps -a --filter name=^aqrl_${E}_ --format 'legacy container {{.Names}} {{.Status}}'
EOF
  fi
fi
if [ -n "$RID" ]; then
  onmain <<EOF
if [ -f $L/$RID.sh ] || [ -f $L/$RID.pid ]; then
  n=\$(python3 - list $E $RID <<'PY' | wc -l
$MAINPS_PY
PY
)
  st=exited; [ "\$n" -gt 0 ] && st=running
  echo "$GS15_MAIN run $RID: \$st (pid \$(cat $L/$RID.pid 2>/dev/null || echo none), \$n live processes)"
  echo "rc file: \$(cat $L/$RID.rc 2>/dev/null || echo none)"
  echo '--- log tail'; tail -n ${TAIL:-8} $L/$RID.log 2>/dev/null || echo 'no log'
elif [ -f $D/runs/$RID.sh ]; then
  echo "legacy run $RID (files in $D)"
  echo "rc file: \$(cat $D/runs/$RID.rc 2>/dev/null || echo none)"
  echo '--- log tail'; tail -n ${TAIL:-8} $LL/$RID.log 2>/dev/null || echo 'no log'
else
  echo "no run $RID of $E (neither $L/$RID.sh nor $D/runs/$RID.sh)"
fi
EOF
else
  onmain <<EOF
live=\$(python3 - list $E <<'PY'
$MAINPS_PY
PY
)
for f in $L/*.sh; do [ -f "\$f" ] || continue; r=\$(basename \$f .sh)
  n=\$(echo "\$live" | awk -v r=\$r '\$2 == r' | wc -l); st=exited; [ \$n -gt 0 ] && st=running
  echo "$GS15_MAIN \$r \$st pid \$(cat $L/\$r.pid 2>/dev/null || echo none) (\$n live processes) rc \$(cat $L/\$r.rc 2>/dev/null || echo none)"; done
for f in $D/runs/*.rc; do [ -f "\$f" ] && echo "legacy \$(basename \$f .rc) rc \$(cat \$f)"; done
[ -d $D ] && du -sh $D 2>/dev/null
true
EOF
fi
