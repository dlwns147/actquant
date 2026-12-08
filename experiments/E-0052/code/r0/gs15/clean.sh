#!/bin/bash
# clean.sh <E> — stop the experiment's processes in aqrl_main (only those with AQRL_EXP=<E>; the container itself and
# other experiments' runs stay), remove its exited aqrl_<E>_* containers and its gs15 copy (/SSD/actquant_rloop/<E>).
# Refuses while an old per-run container aqrl_<E>_* still runs (pull the results first: pull.sh <E>). Pull before you
# clean: a run still going in aqrl_main is killed. Touches nothing else: the images, assets/, models/ and aqrl_main stay.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: clean.sh <E>}; check_exp "$E"
D=$GS15_ROOT/$E
gs15 bash -s <<EOF
set -u
run=\$(docker ps --filter name=^aqrl_${E}_ --format '{{.Names}}')
[ -n "\$run" ] && { echo "still running: \$run — nothing removed"; exit 3; }
if docker inspect $GS15_MAIN > /dev/null 2>&1 && [ "\$(docker inspect -f '{{.State.Status}}' $GS15_MAIN)" = running ]; then
  docker exec -i -u $GS15_UIDGID $GS15_MAIN python3 - kill $E <<'PY' || { echo "processes of $E left in $GS15_MAIN — nothing removed"; exit 3; }
$MAINPS_PY
PY
fi
for c in \$(docker ps -a --filter name=^aqrl_${E}_ --format '{{.Names}}'); do
  case "\$c" in aqrl_${E}_*) docker rm "\$c" > /dev/null && echo "removed container \$c";; esac
done
if [ -d "$D" ]; then
  sz=\$(du -sh "$D" | cut -f1)
  rm -rf "$D" 2>/dev/null
  # a root-owned leftover (e.g. a mount point docker created) is removed through a throw-away container, same path only
  [ -d "$D" ] && docker run --rm -v $GS15_ROOT:/r $GS15_IMAGE rm -rf "/r/$E" > /dev/null 2>&1
  [ -d "$D" ] && { echo "could not remove $D"; exit 4; }
  echo "removed $D (\$sz)"
else
  echo "no $D"
fi
EOF
