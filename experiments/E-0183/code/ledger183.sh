#!/bin/bash
# E-0183: engine's own ledger (bytes_per_seq via ledger170.py, E-0180 engine copy) for every plan under quad (DM 1). usage: ledger183.sh GPU
X=/SSD/actquant_rloop/E-0183; X180=/SSD/actquant_rloop/E-0180; mkdir -p $X/results/ledger; cd $X/results/ledger
source $X180/code/env170e.sh
export CUDA_VISIBLE_DEVICES=$1 E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=8 E126_BP=0 E169_CHUNK=128
for p in HX1017 B2old B2T B2cT DB7T C5q C5n H0_5 H6_11 H12_17 H18_23 CTRL; do
  E170_DM=1 python3 -u $X180/code/ledger170.py $X/plans/$p.pt ledger_${p}_dm1.json > ledger_${p}_dm1.log 2>&1; echo "$p dm1 rc $?"
done
echo LEDGER-DONE
