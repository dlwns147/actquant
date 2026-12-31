#!/bin/bash
# k365oc.sh SPEC.. (step 381) = k365o.sh (arm O, driver joint199; run as it is, not edited) with cut381/ on PYTHONPATH: the state cuts of a step in one pass over all layers (cut381.py). Same outputs, names, refusals, env knobs; full checks at the first 8 events and every 16th (K381_EVERY). A run whose log does not show the layer at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs; export PYTHONPATH=$C/cut381${PYTHONPATH:+:$PYTHONPATH}
bash $C/k365o.sh "$@"; r=$?; [ "${K365_DRY:-}${K358_DRY:-}" = "" ] || exit $r
for j in "$@"; do grep -q "^\[cut381\] end: changed \['cut365'\]; events [1-9]" $L/${j}_pk.log 2>/dev/null || { echo "$j FAIL: cut381 was not at work"; r=1; }; done; exit $r
