#!/bin/bash
# exec_6: MATH-500 thinking lane: lane94m.sh <gpu> <arm> [<arm> ...]; arms run in order, each resume-safe (finished item ids skipped), B 24 (fp16: 16), n 300, cap 16384.
G=$1; shift
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -ge 1024 ] && { echo "lane: GPU $G busy"; exit 4; }
mkdir $R/logs/gpu$G.lock 2>/dev/null || { echo "GPU $G locked"; exit 4; }
trap "rmdir $R/logs/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5; mkdir -p $R/math
rc=0
for A in "$@"; do
  B=24; [ $A = fp16 ] && B=16
  echo "lane GPU $G arm $A at $(date -Is)"
  python -u $E94/code/run94.py --arm $A --out $R/math --n 300 --B $B --cap 16384 || { r=$?; echo "arm $A rc $r"; rc=$r; }
done
exit $rc
