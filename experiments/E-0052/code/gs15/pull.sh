#!/bin/bash
# pull.sh <E> — bring gs15 results of <E> to where you are (files newer there or missing here; nothing is deleted).
#   cluster: gs15:/NAS/SJ/actquant/rloop/experiments/<E>/results/logs/ (aqrl_main runs) and, for legacy runs (E-0050 /
#            E-0051), gs15:/SSD/actquant_rloop/<E>/.../experiments/<E>/results/ -> experiments/<E>/results/
#   inside aqrl_main: aqrl_main runs already write into the project (nothing to do); legacy results are copied from
#            /SSD/actquant_rloop/<E>/... into /NAS/SJ/actquant/rloop/experiments/<E>/results/.
# Other records (report.md, jobs.jsonl, code) move between the sites only through git (rloop-records).
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: pull.sh <E>}; check_exp "$E"
LEG=$GS15_ROOT/$E/nas/actquant/rloop/experiments/$E/results/
DEST=${PULL_DEST:-$PROJ/experiments/$E/results}   # PULL_DEST: tests only
mkdir -p "$DEST"
if [ "$GS15_IN_MAIN" = 1 ]; then
  [ -d "$LEG" ] && cp -ru "$LEG". "$DEST/" && echo "copied legacy $E results"
  echo "aqrl_main runs of $E write into $(logdir "$E") directly"
else
  ok=0
  if gs15 test -d "$(logdir "$E")"; then
    mkdir -p "$DEST/logs"
    rsync -a --update -e "$GS15_RSYNC_SSH" "$GS15_HOST:$(logdir "$E")/" "$DEST/logs/" && echo "pulled $E logs (aqrl_main)" && ok=1
  fi
  if gs15 test -d "$LEG"; then
    rsync -a --update -e "$GS15_RSYNC_SSH" "$GS15_HOST:$LEG" "$DEST/" && echo "pulled $E results (legacy)" && ok=1
  fi
  [ $ok = 1 ] || echo "nothing of $E on gs15"
fi
