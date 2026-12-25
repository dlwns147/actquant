#!/bin/bash
# run103p.sh PART...: price103.py on ONE GPU -> E-0191/out/f/p103_PART.npz, log logs/f_p103_PART.log. Texts: the 32 of step 104 (arm E of r104_0 + r104_1)
#   smoke, smoke_KVARN = 2 texts; KVC_sSEED (KIVI_s0, KVARN_s3) = all 32; KVC_sSEED_LO-HI = texts LO:HI of the 32. Env passes through: B (texts at once: 2; 1 on a 48 GB card, there with S=2048, S=4096, S=6144 apart) HOR PARTS S KREF (default: KIVI 3, KVARN 4) LAB WEIGHTS TAG (added to the file name)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; [ -f out/coef/P75_const.npz ] || { echo "no out/coef/P75_const.npz"; exit 4; }
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for j in "$@"; do sp=r104_0,r104_1 a=0 b=32 k=KIVI s=0
case $j in smoke) sp=r104_0 b=2;; smoke_KVARN) sp=r104_0 b=2 k=KVARN;; *) IFS=_ read -r k s r <<< "$j"; s=${s#s}; [ -z "$r" ] || { a=${r%-*}; b=${r#*-}; };; esac
[[ $k =~ ^(KIVI|KVARN)$ && $s$a$b =~ ^[0-9]+$ ]] || { echo "bad part $j"; exit 2; }; n=p103_$j${TAG:+_$TAG}; L=logs/f_$n.log
KVC=$k SEED=$s python -u $C/price103.py out/f/$n.npz $sp E $a $b ${B:-2} > $L 2>&1 && { grep "^texts\|^[0-9]\|^ok" $L | cut -c1-900; echo "$j ok"; } || { rc=1; tail -n 15 $L | cut -c1-500; echo "$j FAIL"; }; done; exit $rc
