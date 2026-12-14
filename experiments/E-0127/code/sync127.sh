#!/bin/bash
# copy code + inputs to the Slurm assets dir (data-store1/.../E-0127)
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0127
mkdir -p $A/code $A/items $A/logs $A/results
rsync -a --delete --exclude=__pycache__ $X/E-0127/code/ $A/code/
cp -n $X/E-0121/results/calib118.pt $A/calib118.pt; cp $X/E-0127/results/ladder127.json $A/ladder127.json
cp -n $X/E-0118/items/pilot118.json $A/items/; cp -n /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121/items/smoke20.json $A/items/
