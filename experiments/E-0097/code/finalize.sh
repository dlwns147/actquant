#!/bin/bash
# E-0097 finalize (from the login node): bash code/finalize.sh [--smoke N]. Scores on gs15 CPU inside aqrl_main, pulls the files into results/ (smoke: results/smoke/).
set -e
H="ssh -F $HOME/.ssh/origin.conf gs02-gs15"; L=$(cd "$(dirname "$0")/.." && pwd); W=/SSD/actquant_rloop/work/rloop/experiments/E-0097
OUT=results; [ "$1" = --smoke ] && OUT=results/smoke
$H "docker exec -i aqrl_main sh -c 'cat > $W/code/finalize97.py'" < $L/code/finalize97.py
rc=0; $H "docker exec -e CUDA_VISIBLE_DEVICES= aqrl_main bash -c 'source $W/code/env.sh; cd \$TF5; python -B $W/code/finalize97.py $W/final_tmp $*'" || rc=$?
if [ $rc = 0 ]; then
  mkdir -p $L/$OUT
  $H "docker exec aqrl_main tar -C $W/final_tmp -cf - ." | tar -C $L/$OUT -xf - --no-same-owner
fi
$H "docker exec aqrl_main rm -rf $W/final_tmp"
exit $rc
