#!/bin/bash
# exec_12 acceptance chain (ONE GPU, sequential): bash $E98/code/accept12.sh <out_dir> <NTOK> <case> [case ...]
# per case, 8 items x NTOK, B 8, graph ON, Sampler top2 (code/acc12.py):
#   ref  = engine98g as accepted (E93_MF 128, E98H_W4C 0, E98H_PRE 0)
#   w4c  = MF 128 + cached-weight W4 decode GEMM + cached prefill weight (E98H_W4C 1, E98H_PRE 1)
#   t64 / t32 / t16 = w4c at E93_MF 64 / 32 / 16 (row-count tiers: every op at fewer fixed rows)
# Compare with: python3 code/cmp12.py <out_dir>. Exit code = worst run.
O=$1; N=$2; shift 2; rc=0; A="python -u $E98/code/acc12.py"
for c in "$@"; do
  echo "CASE $c $(date +%s)"
  E93_MF=128 E98H_W4C=0 E98H_PRE=0 $A $c $O ref $N || rc=1
  E93_MF=128 E98H_W4C=1 E98H_PRE=1 $A $c $O w4c $N || rc=1
  for m in 64 32 16; do E93_MF=$m E98H_W4C=1 E98H_PRE=1 $A $c $O t$m $N || rc=1; done
  echo "CASE_END $c $(date +%s) rc_so_far $rc"
done
exit $rc
