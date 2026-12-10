#!/bin/bash
# E-0091 dense knap / grid lane (one arm per GPU), engine93sp3, same 104 items as the uniform rows; resumable by item id; never finalizes. usage: lane9.sh <arm>
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw9
(source $E91/code/env_dense6.sh; cd $TF5; timeout 12600 python -u $E91/code/run91k.py --arm $1 --out $R --sel all --B 72 --mem_gib 88)
