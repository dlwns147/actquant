#!/bin/bash
# in the container: run198p.sh A B ..   the named jobs side by side on one card (each through run198h.sh, own Triton cache)
D=$(dirname "$0"); P=(); for j in "$@"; do bash $D/run198h.sh $j & P+=($!); sleep 20; done; rc=0; for p in ${P[@]}; do wait $p || rc=1; done; [ $rc = 0 ] && echo "PAIR DONE"; exit $rc
