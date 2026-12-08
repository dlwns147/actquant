#!/bin/bash
# status.sh <E> [<run_id>] — one ssh call: container state, exit code file and the last log lines of a run
# (without run_id: every aqrl_<E>_* container and runs/*.rc of the experiment).
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: status.sh <E> [run_id]}; check_exp "$E"; RID=${2:-}
D=$GS15_ROOT/$E
if [ -n "$RID" ]; then
  gs15 "s=\$(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}} started={{.State.StartedAt}} finished={{.State.FinishedAt}}' aqrl_${E}_${RID} 2>/dev/null || echo 'no container');
        echo \"container aqrl_${E}_${RID}: \$s\"; echo \"rc file: \$(cat $D/runs/$RID.rc 2>/dev/null || echo none)\";
        echo '--- log tail'; tail -n ${TAIL:-8} $D/nas/actquant/rloop/experiments/$E/results/logs/$RID.log 2>/dev/null || echo 'no log'"
else
  gs15 "docker ps -a --filter name=^aqrl_${E}_ --format '{{.Names}} {{.Status}}'; for f in $D/runs/*.rc; do [ -f \"\$f\" ] && echo \"\$(basename \$f .rc) rc \$(cat \$f)\"; done; du -sh $D 2>/dev/null"
fi
