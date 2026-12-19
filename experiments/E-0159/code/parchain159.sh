#!/bin/bash
# parchain159.sh: sequential parity runs "plan:variants" on the current GPU. usage: parchain159.sh tag plan:vars plan:vars ...
LAY=all; tag=$1; shift
for pv in "$@"; do p=${pv%%:*}; v=${pv##*:}; python code/parity159.py cap/cap_a.pt plans/plan_$p.pt results/par_${p}_$tag.json $v 2048 $LAY 64 || exit 1; done
