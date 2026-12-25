#!/bin/bash
# run102p.sh PART...: price102.py on ONE GPU. PART = SPEC-LO-HI (rows LO:HI of specs/SPEC.json, sorted by length) -> E-0191/out/f/p75_PART.npz, log logs/f_p75_PART.log
#   test-SPEC = finite differences (log only); a prefix W_ (W_SPEC-LO-HI, test-W_SPEC) sets OBJ=W. Env passes through: STRIDE WARM LAB SEED B (texts at once, 2) TMAX OBJ
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for j in "$@"; do L=logs/f_p102_$j.log; O=out/f/p102_$j.npz; IFS=- read -r a b c <<< "${j/W_/}"; o=${OBJ:-N}; [[ $j != *W_* ]] || o=W
case $a in test) X=(test $b -);; *) X=($O $a - $b $c ${B:-2});; esac
OBJ=$o python -u $C/price102.py "${X[@]}" > $L 2>&1 && { grep -v "arning\|transformers\|^Loading" $L | tail -n 40 | cut -c1-700; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
