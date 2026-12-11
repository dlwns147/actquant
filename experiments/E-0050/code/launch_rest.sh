#!/bin/bash
# launch_rest.sh — helper (started with kit.sh bg, time-limited): for each full shard k = 1..7, wait until the sanity
# container that holds its GPU has exited (sanity2-s<k> on GPU k for k = 1..6, sanity2-s0 on GPU 7), then launch
# E-0050-full-s<k> there through launch.sh (jobs.jsonl lines written by launch.sh). If that GPU was taken by someone
# else, the shard takes any GPU free_gpus.sh reports. Shard 1 also computes the ACC calibration.
set -u
P=/login2-data/leesangjun/SJ/actquant/rloop; cd $P || exit 1
source tools/gs15/common.sh
SOCK=$P/experiments/E-0050/results/tmp/cm-%r@%h; mkdir -p $P/experiments/E-0050/results/tmp
SSH="$GS15_SSH -o ControlMaster=auto -o ControlPath=$SOCK -o ControlPersist=120"
PIP="pip install -q --no-deps --user /NAS/SJ/actquant/wheels503/math_verify-0.9.0-py3-none-any.whl /NAS/SJ/actquant/wheels503/latex2sympy2_extended-1.11.0-py3-none-any.whl /NAS/SJ/actquant/wheels503/antlr4_python3_runtime-4.11.0-py3-none-any.whl"
C=/NAS/SJ/actquant/rloop/experiments/E-0050/code
declare -A SAN=([1]=s1 [2]=s2 [3]=s3 [4]=s4 [5]=s5 [6]=s6 [7]=s0)
declare -A DONE=()
while [ ${#DONE[@]} -lt 7 ]; do
  for k in 1 2 3 4 5 6 7; do
    [ -n "${DONE[$k]:-}" ] && continue
    st=$($SSH $GS15_HOST "docker inspect -f '{{.State.Status}}' aqrl_E-0050_E-0050-sanity2-${SAN[$k]} 2>/dev/null || echo gone")
    [ "$st" = running ] && continue
    pre=""; [ $k = 1 ] && pre="python -u calib50.py --parts acc && "
    CMD="$PIP && cd $C && ${pre}python -u run50.py --shard $k/8 --wait_calib 7200 --gen_items 4"
    if NOPUSH=1 bash experiments/E-0050/code/launch.sh E-0050-full-s$k $k "$CMD"; then DONE[$k]=1; continue; fi
    # GPU k refused (taken by another user): drop the refused launch's failed line is already written; try a free GPU
    f=$(bash tools/gs15/free_gpus.sh | tr ',' '\n' | head -1)
    if [ -n "$f" ] && NOPUSH=1 bash experiments/E-0050/code/launch.sh E-0050-full-s$k-g$f $f "$CMD"; then DONE[$k]=1; fi
  done
  [ ${#DONE[@]} -lt 7 ] && sleep 60
done
$SSH -O exit $GS15_HOST 2>/dev/null
rm -rf $P/experiments/E-0050/results/tmp
echo "all shards launched $(date -Is)"
