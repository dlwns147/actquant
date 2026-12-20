#!/bin/bash
# E-0182: engine's own ledger (bytes_per_seq) for every plan under quad (DM 1) and HX1017 under nearest (DM 0). One GPU, serial.
X=/SSD/actquant_rloop/E-0182; X180=/SSD/actquant_rloop/E-0180; mkdir -p $X/results/ledger; cd $X/results/ledger
source $X180/code/env170e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X159/auto159.json:auto_max E93_MF=8 E126_BP=0 E169_CHUNK=128
for p in HX1017 A B C D AB; do
  E170_DM=1 python3 -u $X180/code/ledger170.py $X/plans/$p.pt ledger_${p}_dm1.json > ledger_${p}_dm1.log 2>&1; echo "$p dm1 rc $?"
done
E170_DM=0 python3 -u $X180/code/ledger170.py $X/plans/HX1017.pt ledger_HX1017_dm0.json > ledger_HX1017_dm0.log 2>&1; echo "HX1017 dm0 rc $?"
