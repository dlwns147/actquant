#!/bin/bash
# exec_13 production launcher on engine98i (NOT run by exec_13: the brief says no production rows). One Slurm RTXPro6000 job per (row, set),
# same items / seeds / cap 32,768 / Tmax rule as launch10.sh / launch100g.sh, largest B (packed98i's formula).
# engine98i rows are a DIFFERENT engine from engine98g (D-081, not bitwise): every arm of one contrast must come from this launcher.
#   bash code/launch13.sh e98  <ROW> <SET>     ROW: A0 fp A1 A2 A3 A5 S2_GGA_PW S3_GGA44 S4_HybridQuant Sb; SET: e90 | new200
#   bash code/launch13.sh e100 <ARM> <SET>     ARM: R K K2 S Sb S5 K3S5 K3Sb K2S5 K2Sb (E-0100 arms100)
# Optional env: MF=<rows per forward> (default 128; A0 / fp need 64, as before). Outputs: /SSD/actquant_rloop/E-0098/raw98i/<SET>/, /SSD/actquant_rloop/E-0100/raw98i/.
set -eu
X=/SSD/actquant_rloop/work/rloop/experiments; R=$X/E-0098/results; N200=$X/E-0097/results/items/new200.json
kind=$1; row=$2; set=$3; it=""; [ "$set" = new200 ] && it="--items $N200"
mf=${MF:-128}; case $row in A0|fp) mf=${MF:-64};; esac
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098
if [ $kind = e98 ]; then
  J="--rows-json $R/freeze_s2/rows.json"; case $row in S3_GGA44) J="--rows-json $R/freeze_s3/rows.json";; S4_HybridQuant) J="--rows-json $R/freeze_s4/rows.json";; esac
  bash code/sjob.sh E-0098-i-$row-$set rtx "E93_MF=$mf python -u $X/E-0098/code/packed98i.py --row $row $J --out /SSD/actquant_rloop/E-0098/raw98i/$set --sel all $it"
else
  bash code/sjob.sh E-0100-i-$row-$set rtx "E93_MF=$mf python -u $X/E-0098/code/run100i.py --row $row --name ${row}_$set --out /SSD/actquant_rloop/E-0100/raw98i --sel all $it"
fi
