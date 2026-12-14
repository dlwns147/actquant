#!/bin/bash
# E-0121 p1 refit (Slurm, after anchors121.sh ended): fit121b (intercept per family; see its docstring) -> joint plans again.
# The anchors job's own joint plans (origin fit) are kept as anchors/joint121_origin_plans; the new ones take anchors/joint121_plans
# (the path cell121 reads). Marker anchors/REFIT_DONE gates the Kmix / JNT grid chains (disp121b).  cwd /SSD/actquant_rloop/E-0121.
S=anchors; set -x
python code/fit121b.py $S $S/kvcal121.pt calib118.pt $E67/results/gga_plan.pt plans $S/fit121b.json | tee $S/logs/fitb.log
[ -s $S/fit121b.json ] || { echo "fit121b failed"; exit 1; }
[ -d $S/joint121_plans ] && [ ! -d $S/joint121_origin_plans ] && mv $S/joint121_plans $S/joint121_origin_plans
rm -rf $S/joint121_plans; mkdir -p $S/joint121_plans
python code/plan121.py joint $S/kvcal121.pt calib118.pt $S/fit121b.json code/reservation.json $S/joint121_plans 96,128,160 8192,16384 400 | tee $S/logs/jointb.log
[ -s $S/joint121_plans/joint121.json ] && touch $S/REFIT_DONE
echo "== refit done $(date +%T)"
