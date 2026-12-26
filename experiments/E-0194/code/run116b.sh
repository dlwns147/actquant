#!/bin/bash
# run116b.sh (= run116.sh with four texts at once) W_S ...: W = m | r1 | r2 (weights), S = switch token: price116.py on one GPU, state and KV prices of the log-odds of sure answer tokens -> E-0191/out/f/p116_W_S.npz
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; rc=0; export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ODDS=1 HOR=2048 KVC=KIVI KREF=3
for j in "$@"; do w=${j%_*} s=${j#*_}; L=logs/f_p116_$j.log; WEIGHTS=$A/E-0194/w116_$w.npz S=$s python -u $C/price116.py out/f/p116_$j.npz t116_$s - 0 ${NT:-99} ${B:-4} > $L 2>&1 && { grep "^texts\|^[0-9]\|^ok" $L | cut -c1-330; echo "$j ok"; } || { rc=1; tail -n 12 $L | cut -c1-400; echo "$j FAIL"; }; done; exit $rc
