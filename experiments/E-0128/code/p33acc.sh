#!/bin/bash
# E-0128 p33 step 4 launcher (NOT yet run: GPU 2 was taken by E-0128-p35-gen at 02:25 gs15 time). usage (login node): bash code/p33acc.sh <gpu>  — starts only if the GPU is < 100 MiB, checked in the same command.
# Arms (state fixed = DG82 plan 9,078,880 B, KV bytes = K3 uniform; MATH fresh120_p12, seeds 0-3, W4 deployment): PG33 = KV from per-token Eq. 8 costs (kv_G33), PJ33 = KV from p9 chunked-JSD costs (= p22 kv_MXDP). Control DG82 (K3 uniform) already measured, seeds 0-5.
G=${1:?gpu}; F="-F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0128
tar -cf - results/p33plans/kv_G33.json | ssh $F "docker exec -i aqrl_main bash -c 'mkdir -p $R/p33/addr && tar -C $R/p33/addr --strip-components=2 -xf -'"
ssh -n $F "docker exec aqrl_main bash -lc 'U=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d \" \"); [ \$U -lt 100 ] || { echo GPU $G busy \$U MiB; exit 3; }
cat >> $R/p12/accjobs.txt <<XX
PG33|M|$R/p33/addr/kv_G33.json DG82 $R/p27/plan_DG82.pt 9078880|0,1
PG33r|M|$R/p33/addr/kv_G33.json DG82 $R/p27/plan_DG82.pt 9078880|2,3
PJ33|M|$R/p12/plans/kv_MXDP.json DG82 $R/p27/plan_DG82.pt 9078880|0,1
PJ33r|M|$R/p12/plans/kv_MXDP.json DG82 $R/p27/plan_DG82.pt 9078880|2,3
XX
nohup bash $R/p12/p12acc.sh $G PG33 PG33r PJ33 PJ33r > $R/p33/acc_chain.log 2>&1 &'"
