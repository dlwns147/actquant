#!/bin/bash
# k361c.sh SPEC.. (step 381) = k365.sh (arm X, driver joint187; run as it is, not edited) with cut381/ on PYTHONPATH: the state cuts of a step in one pass over all layers (cut381.py). Same outputs, names, refusals, env knobs; full checks at the first 8 events and every 16th (K381_EVERY). A run whose log does not show the layer at work counts as failed
# Not k361.sh: that one runs arm X with refill346.py, whose state cuts are the old ungrouped ones, so there is no cut365 to change; k365.sh = k361.sh for arm X with the grouped cuts, same bytes (t365.sh)
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs; export PYTHONPATH=$C/cut381${PYTHONPATH:+:$PYTHONPATH}
bash $C/k365.sh "$@"; r=$?; [ "${K365_DRY:-}${K358_DRY:-}" = "" ] || exit $r
for j in "$@"; do grep -q "^\[cut381\] end: changed \['cut365'\]; events [1-9]" $L/${j}_pk.log 2>/dev/null || { echo "$j FAIL: cut381 was not at work"; r=1; }; done; exit $r
