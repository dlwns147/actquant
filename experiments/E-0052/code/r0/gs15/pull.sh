#!/bin/bash
# pull.sh <E> — copy gs15:/SSD/actquant_rloop/<E>/.../experiments/<E>/results/ into experiments/<E>/results/
# (files newer on gs15 or missing here; nothing is deleted on either side).
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: pull.sh <E>}; check_exp "$E"
mkdir -p "$PROJ/experiments/$E/results"
rsync -a --update -e "$GS15_RSYNC_SSH" "$GS15_HOST:$GS15_ROOT/$E/nas/actquant/rloop/experiments/$E/results/" \
  "$PROJ/experiments/$E/results/" && echo "pulled $E results"
