#!/bin/bash
# clean.sh <E> — remove the experiment's gs15 copy (/SSD/actquant_rloop/<E>) and its exited aqrl_<E>_* containers.
# Refuses while one of them still runs (pull the results first: pull.sh <E>). Touches nothing else: only containers
# named aqrl_<E>_* and only that one folder; the images, assets/ and models/ stay.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: clean.sh <E>}; check_exp "$E"
D=$GS15_ROOT/$E
gs15 bash -s <<EOF
set -u
run=\$(docker ps --filter name=^aqrl_${E}_ --format '{{.Names}}')
[ -n "\$run" ] && { echo "still running: \$run — nothing removed"; exit 3; }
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
