#!/bin/bash
# E-0091 hybrid FP arm lane (one GPU): items with order % 2 == $1 of cells A / B (timing 8 + n_rest of plan6), hyb93b BF16 engine, resumable by item id; never finalizes.
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091
(source $E91/code/env_hybrid6.sh; cd $TF5; timeout 14400 python -u $E91/code/run91hf.py --out /SSD/actquant_rloop/E-0091/raw10 --sel all --part $1/2 --mem_gib 88)
