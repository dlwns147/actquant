#!/bin/bash
# exec_10: sequential peak runs on GPU 2: lane94depall.sh <run_id> <step> ...   step = peak:<arm> | identpg  (outputs results/dep/); one stamp pair + one jobs.jsonl end line for the lane
RID=$1; shift
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093
export CUDA_VISIBLE_DEVICES=2; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
s=$(date +%s); echo "START $s $(hostname) GPUS=$CUDA_VISIBLE_DEVICES"; rc=0
for st in "$@"; do
  case $st in
    identpg) python -u $E94/code/dep94.py --arm T24a_prog --mode ident --s 128 --cap 400 --cases "2:0,1;1:1" --out $E94/results/dep/ident_pg.json ;;
    peak:*) a=${st#peak:}; python -u $E94/code/dep94.py --arm $a --mode peak --out $E94/results/dep/peak_$a.json ;;
  esac
  r=$?; echo "STEP $st rc $r"; [ $r != 0 ] && rc=$r
done
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $E94/jobs.jsonl
exit $rc
