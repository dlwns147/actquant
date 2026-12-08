#!/bin/bash
# clean.sh <E> — stop the experiment's processes in aqrl_main: only those whose environment has AQRL_EXP=<E> (never by
# user or command name; the container and other experiments' runs stay). Never deletes records: the logs, .sh, .pid and
# .rc in /NAS/SJ/actquant/rloop/experiments/<E>/ stay (they are the experiment's records, synced by git).
# Legacy part (E-0050 / E-0051 style): refuses while a per-run container aqrl_<E>_* still runs (cluster side) or, from
# inside aqrl_main where docker is not available, while a legacy run of <E> has no .rc; otherwise removes the exited
# aqrl_<E>_* containers (cluster side only) and the legacy copy /SSD/actquant_rloop/<E> (pull.sh <E> first).
# Works from the cluster and from inside aqrl_main.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: clean.sh <E>}; check_exp "$E"
D=$GS15_ROOT/$E
# 1) legacy guard (before anything is killed)
if [ "$GS15_IN_MAIN" != 1 ]; then
  run=$(onhost <<EOF
docker ps --filter name=^aqrl_${E}_ --format '{{.Names}}'
EOF
) || { echo "cannot reach gs15"; exit 1; }
  [ -n "$run" ] && { echo "still running: $(echo $run) — nothing done"; exit 3; }
else
  open=$(onmain <<EOF
for f in $D/runs/*.sh; do [ -f "\$f" ] || continue; [ -f "\${f%.sh}.rc" ] || basename "\$f" .sh; done
EOF
)
  [ -n "$open" ] && { echo "legacy runs of $E without .rc (maybe still running; check from the cluster): $(echo $open) — nothing done"; exit 3; }
fi
# 2) processes in aqrl_main
onmain <<EOF || { echo "processes of $E left in $GS15_MAIN"; exit 3; }
python3 - kill $E <<'PY'
$MAINPS_PY
PY
EOF
# 3) legacy leftovers
if [ "$GS15_IN_MAIN" != 1 ]; then
  onhost <<EOF
for c in \$(docker ps -a --filter name=^aqrl_${E}_ --format '{{.Names}}'); do
  case "\$c" in aqrl_${E}_*) docker rm "\$c" > /dev/null && echo "removed legacy container \$c";; esac
done
EOF
fi
onmain <<EOF
if [ -d "$D" ]; then sz=\$(du -sh "$D" | cut -f1); rm -rf "$D" && echo "removed legacy $D (\$sz)" || { echo "could not remove $D"; exit 4; }; fi
echo "records kept: $(logdir $E)"
EOF
