#!/bin/bash
# E-0104 one-command rerun (from the project root, login node): copy the E-0100 rows that live on the cluster side to gs15, run classes104.py in aqrl_main
# (CPU only, rows read in place), pull per_item.jsonl / thresholds.json / inventory.json, rebuild tables.md / transitions.md. Rerun when E-0100 arms finish.
set -eu
X=experiments/E-0104; SSHO="-F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"; H=gs02-gs15; D=/SSD/actquant_rloop/E-0104
RAWC=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw
ssh $SSHO $H "mkdir -p $D/raw100c $D/out"
rsync -a -e "ssh $SSHO" $RAWC/ $H:$D/raw100c/
scp $SSHO $X/code/classes104.py $H:$D/classes104.py
ssh $SSHO $H "docker exec -u 1001 aqrl_main bash -c 'export USER=eco LOGNAME=eco HOME=$D TORCHINDUCTOR_CACHE_DIR=$D/cache; source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; cd $D; python3 classes104.py $D/out --procs 16 --raw100 /SSD/actquant_rloop/E-0100/raw $D/raw100c'" 2>&1 | tail -5
mkdir -p $X/results
for f in per_item.jsonl thresholds.json inventory.json; do scp $SSHO $H:$D/out/$f $X/results/$f; done
python3 $X/code/tables104.py $X/results
