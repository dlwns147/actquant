#!/bin/bash
# thr.sh <method STEPo|STEPr|PACEo|PACEr|fp32> <items name> <cap> <n or 0> <tag>   (GPU from CUDA_VISIBLE_DEVICES; one repeat)
X=/SSD/actquant_rloop/E-0160; R=/SSD/actquant_rloop/E-0128; E=/SSD/actquant_rloop/E-0156; M=$1; IT=$E/items/$2.json; CAP=$3; N=$4; TAG=$5
source $R/code125/env128a.sh
export TRITON_CACHE_DIR=/tmp/triton160th_$CUDA_VISIBLE_DEVICES E132_LS=0 E125_FQ=1 E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead E121_S32_OWNERCHK=1
SQ=/SSD/actquant_rloop/E-0054/StateQuant/src
COMMON="--kv K3 --mb 0 --res $R/code125/reservation.json --items $IT --k 0 --cap $CAP --max-seqs 128 --util 0.85 --out $X/thr_out --tag $TAG ${N:+--n $N}"; [ "$N" = 0 ] && COMMON="--kv K3 --mb 0 --res $R/code125/reservation.json --items $IT --k 0 --cap $CAP --max-seqs 128 --util 0.85 --out $X/thr_out --tag $TAG"
P="--state-bytes"
case $M in
  STEPo) export PYTHONPATH=$E/code_p3:$R/code52:$SQ:$PYTHONPATH; python -u $E/code_p3/run131p.py $COMMON --state STEP579 --s32 $E/planfiles/plan_STEP579.pt --state-bytes 9108064 ;;
  STEPr) export PYTHONPATH=$X/code/rep2:$R/code52:$SQ:$PYTHONPATH; python -u $X/code/rep2/run131.py $COMMON --state STEP579 --s32 $E/planfiles/plan_STEP579.pt --state-bytes 9108064 ;;
  PACEo) export PYTHONPATH=$E/code_p3:$R/code52:$SQ:$PYTHONPATH; python -u $E/code_p3/run131p.py $COMMON --state PACE48 --state-bytes 10125312 ;;
  PACEr) export PYTHONPATH=$X/code/pace:$R/code52:$SQ:$PYTHONPATH PACE_SCALE=fp16 E160_CHUNK=256; python -u $X/code/pace/run131r.py $COMMON --state PACE48 --state-bytes 10125312 ;;
  fp32) export E125_FQ=0 PYTHONPATH=$E/code_p3:$R/code52:$SQ:$PYTHONPATH; python -u $E/code_p3/run131p.py $COMMON --state fp32 ;;
esac
rc=$?; rm -rf /tmp/triton160th_$CUDA_VISIBLE_DEVICES; exit $rc
