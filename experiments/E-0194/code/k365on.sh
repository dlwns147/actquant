#!/bin/bash
# k365on.sh SPEC.. (step 378) = k365o.sh (run as it is, not edited) with nb378/ on PYTHONPATH: uploads do not wait for the card (nb378.py). Same outputs, names, refusals, checks, env knobs. A run whose log does not show the layer at work counts as failed
C=$(cd "$(dirname "$0")" && pwd); L=/SSD/actquant_rloop/E-0191/logs; export PYTHONPATH=$C/nb378${PYTHONPATH:+:$PYTHONPATH}
bash $C/k365o.sh "$@"; r=$?; [ "${K365_DRY:-}${K358_DRY:-}" = "" ] || exit $r
for j in "$@"; do grep -q "^\[nb378\] end: changed \['pkv179k'.*; uploads [1-9]" $L/${j}_pk.log 2>/dev/null || { echo "$j FAIL: nb378 was not at work"; r=1; }; done; exit $r
