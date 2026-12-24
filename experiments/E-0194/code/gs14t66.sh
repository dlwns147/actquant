#!/bin/bash
# gs14t66.sh GPU JOB...: step 66, JOB = ARM_k, exact state + law ARM on specs/t66_ARM_k.json, one after another on one gs14 GPU (container aqrl_e187, ours); refuses a busy GPU; results and log come back after each
G=$1; shift; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for j in "$@"; do a=${j%_*}; n=t66_$j; (cd $D && tar cf - E-0191/specs/$n.json E-0191/out/coef/${a}_lin.npz) | ssh -F $F gs02-gs14 "tar xf - -C $R"
 $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash /SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191u.sh $n:$a:HX1017'"; r=$?
 $S "cd $R && tar cf - E-0191/logs/f_$n.log \$(ls E-0191/out/f/$n.jsonl* 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $j rc $r"; done; exit $rc
