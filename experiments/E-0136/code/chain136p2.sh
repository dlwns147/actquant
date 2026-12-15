#!/bin/bash
# E-0136 p2 JSD chain (inside aqrl_main): 15 plan cells vs teacher40. usage: chain136p2.sh <gpu>
G=$1; cd /SSD/actquant_rloop/E-0136
B="python -u code/strided136.py --traces p6/traces118p6.json --sub sub40.json"
W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
[ -e cells/p2/DONE ] || { bash code/job136.sh p2-jsd $G "$B --teacher-file cells/teacher40.pt --model $W4 --cellfile code/cells_p2.txt --out cells/p2" && touch cells/p2/DONE; }
