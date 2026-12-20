#!/bin/bash
# E-0173 p1 qualification (one GPU, serial): kernel-level + engine-level checks of DM 3 (SR-q) and DM 4 (B2), switch-off sha, ledgers. Logs in out/.
X=/SSD/actquant_rloop/E-0173; cd $X; mkdir -p out; source $X/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
step() { n=$1; shift; echo "== $n $(date +%T)"; "$@" > $X/out/$n.log 2>&1; echo "rc $? $n"; tail -n 3 $X/out/$n.log | cut -c1-300; }
cd $X/out
step selftest python3 $X/code/selftest173.py
step phase python3 $X/code/test_dith_kernel170.py
for dm in 3 4 1; do E93_MF=4 step kt_dm$dm python3 -u $X/code/ktest170.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt /SSD/actquant_rloop/E-0168/plans/plan_DB7.pt kt_dm$dm.json 0,11,23 300 $dm check; done
export E98T_MARGIN=4 E93_MF=16 E126_BP=0 E169_CHUNK=128 E170_CAPS=40,90,150,256,64,120,200,256 E170_B=4 E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt
E170_DM=0 E170_TEST=0 step t_dm0 python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm0.json 256 8
for dm in 3 4; do E170_DM=$dm E170_TEST=1 E170_ORL=0,23 step t_dm$dm python3 -u $X/code/test170.py $E168_PLAN /SSD/actquant_rloop/E-0169/p1/zebra8.json t_dm$dm.json 256 8; done
export E168_PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt E93_MF=8
for dm in 0 1 3 4; do E170_DM=$dm step ledger_hx_dm$dm python3 -u $X/code/ledger170.py $E168_PLAN ledger_hx_dm$dm.json; done
# ---- preflight: one unit of every arm through the whole path to the final score (HX1017 plan, smoke items, graph on), and matched-workload throughput windows
cd $X; P=$X/p3; mkdir -p $P/preflight; Q=$P/preflight/queue_pf.txt; : > $Q; S=/SSD/actquant_rloop/E-0168/items; PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt; SV=$X/code/serve170.sh
for a in nearest quad srq b2; do
  echo "${a}_pf_math $PLAN math 162001 $S/smoke_math.json $P/preflight/score 16384 $X/code/env170_$a.sh $SV" >> $Q
  echo "${a}_pf_zebra $PLAN zebra 162001 $S/smoke_zebra.json $P/preflight/score 16384 $X/code/env170_$a.sh $SV" >> $Q
done
mkdir -p $P/logs; E170_SKIPFREE=1 bash $X/code/queue_score170.sh ${CUDA_VISIBLE_DEVICES:-0} $Q > $P/preflight/worker.log 2>&1; echo "preflight rc $?"
mkdir -p $X/out/tp; cd $X/out
for a in nearest quad srq b2; do
  ( source $X/code/env170_$a.sh; export E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E168_PLAN=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt E93_MF=256 E170_SEEDBASE=169000
    nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=memory.used --format=csv,noheader > tp/gpu_before_$a.txt
    python3 -u $X/code/run170.py --row K3P --task math --seed 169000 --out tp --items /SSD/actquant_rloop/E-0168/items/tp_mix512.json --n 256 --cap 16384 --name $a --no-rows --window 300 > tp/$a.log 2>&1 ); echo "tp $a rc $?"
done
echo QUAL-DONE
