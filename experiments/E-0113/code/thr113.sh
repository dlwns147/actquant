#!/bin/bash
# E-0113 smoke (c): throughput at max batch (128 seqs, util .85) on 128 MATH TRAIN items (thr113.json), cap 16,384, 480 s window, one arm per GPU:
# plain vllm111 K (KV3 + fp32) vs EV3 SnapKV-D at the audit B_b vs EV3 SnapKV-D at B_b = 1024 (scoring rounds start after ~1.2K tokens).
# usage: thr113.sh "<3 gpus>" <tag>
C=/SSD/actquant_rloop/E-0113/code; I=/SSD/actquant_rloop/E-0113/items/thr113.json; O=/SSD/actquant_rloop/E-0113/thr
G=($1); T=$2; A="--items $I --k 0 --cap 16384 --max-seqs 128 --util 0.85 --max-sec 480 --out $O"
bash $C/job113.sh thr_plainK_$T ${G[0]} "python $C/run113.py --plain --b 3 $A"
bash $C/job113.sh thr_ev3audit_$T ${G[1]} "python $C/run113.py --b 3 --scorer snap --Bb audit $A"
bash $C/job113.sh thr_ev3b1024_$T ${G[2]} "python $C/run113.py --b 3 --scorer snap --Bb 1024 --tag thr $A"
