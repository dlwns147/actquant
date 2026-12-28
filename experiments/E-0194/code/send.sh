#!/bin/bash
# send.sh gs14|slurm HOURS "NOTE" SPEC (from rloop/): the ONLY way to send an accuracy run of the main comparison: setcheck.py against settings.json first, refused when anything differs
cd "$(dirname "$0")/../../.." || exit 2; C=$PWD/experiments/E-0194/code; X=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; W=$1; H=$2; N=$3; s=$4
python3 $C/setcheck.py $s || exit 1
case ${s:7:1} in X) k=k194.sh;; N) k=k184.sh;; A|H|I) k=k214.sh;; G|S) k=k100_179.sh;; *) exit 2;; esac
if [ $W = gs14 ]; then python3 scripts/lab.py run E-0194 --gpus 1 --hours $H --on gs14 --note "$N" -- env bash -c "bash $C/gs14b.sh {gpu} $k $s"
else python3 scripts/lab.py run E-0194 --gpus 1 --hours $H --elsewhere "user: Slurm to the full beside gs14" --note "$N" -- env PART=L40S,RTX6000ADA,RTXPro6000 QOS=normal EXCL=n95 bash $C/kjob194.sh $s "bash $X/seed180.sh /SSD/actquant_rloop/E-0194/triton/union180.tar; bash $X/$k $s"; fi
