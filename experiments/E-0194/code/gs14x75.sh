#!/bin/bash
# gs14x75.sh (= gs14x.sh, brings E-0191/out/f/PREFIX_JOB.npz back) GPU SCRIPT PREFIX JOB...: run code/SCRIPT JOB one after another on one gs14 GPU (container aqrl_e187, ours); refuses a busy GPU; that .npz and the log come back after each. Code and specs must be there (tar over ssh)
# P75ENV="STRIDE=8 LAB=own ..." is passed into the container
G=$1; X=$2; P=$3; shift 3; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for j in "$@"; do n=$P$j
 $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export ${P75ENV:-P75=1} CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/$X $j'"; r=$?
 $S "cd $R && tar cf - E-0191/logs/f_$n.log \$(ls E-0191/out/f/$n.npz 2>/dev/null)" | tar xf - -C $D --overwrite; [ $r = 0 ] || rc=1; echo "part $j rc $r"; sleep 3; done; exit $rc
