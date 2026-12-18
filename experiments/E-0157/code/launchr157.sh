#!/bin/bash
# login node: push round-r plan bits, build plan files in the container, launch the 4 replays (a,b on GPU 5; c,d on GPU 6; fp32 reference states reused). usage: launchr157.sh <r> [gpuAB gpuCD]
r=$1; G1=${2:-5}; G2=${3:-6}; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15"; cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0157
tar cf - -C results/plans a_r$r.npy b_r$r.npy c_r$r.npy d_r$r.npy | $SSH "docker exec -i aqrl_main bash -c 'mkdir -p /SSD/actquant_rloop/E-0157/plans && tar xf - -C /SSD/actquant_rloop/E-0157/plans'"
$SSH "docker exec -i aqrl_main bash -s" <<EOF
cd /SSD/actquant_rloop; source E-0128/code/env128g.sh >/dev/null 2>&1
python3 E-0157/code/mkplanfile157.py E-0128/p52/conv/plan_DB7.pt E-0157/plans a_r$r=E-0157/plans/a_r$r.npy b_r$r=E-0157/plans/b_r$r.npy c_r$r=E-0157/plans/c_r$r.npy d_r$r=E-0157/plans/d_r$r.npy > E-0157/plans/hashes_r$r.json; cat E-0157/plans/hashes_r$r.json; echo
P=/SSD/actquant_rloop/E-0157/plans; cd E-0157
export P157_NOREF=1
bash code/launch157.sh $G1 r${r}ab r${r}ab 128 a_r$r=\$P/plan_a_r$r.pt=6998368 b_r$r=\$P/plan_b_r$r.pt=6998368
bash code/launch157.sh $G2 r${r}cd r${r}cd 128 c_r$r=\$P/plan_c_r$r.pt=6998368 d_r$r=\$P/plan_d_r$r.pt=6998368
EOF
for x in ab cd; do echo "{\"run_id\": \"E-0157-p1-r$r$x\", \"event\": \"submitted\", \"t\": $(date +%s), \"eta_min\": 10}" >> jobs.jsonl; done
