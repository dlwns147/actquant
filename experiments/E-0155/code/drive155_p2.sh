#!/bin/bash
# usage (container): drive155_p2.sh <arm> ; 7 workers x 3 plans on GPUs 0-6
R=/SSD/actquant_rloop/E-0155; ARM=$1; mapfile -t P < $R/code/plans21.txt
for w in 0 1 2 3 4 5 6; do
  A=(); for k in 0 1 2; do l=${P[$((w*3+k))]}; A+=("$l"); done
  bash $R/code/launch155_p2.sh $w ${ARM}_w$w plans $ARM ${ARM}_w$w "${A[@]}" &
done; wait
