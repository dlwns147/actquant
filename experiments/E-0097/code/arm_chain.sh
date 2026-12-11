#!/bin/bash
# arm_chain.sh <pickkey> [smoke]: arm chain for one Tc pick. full: E-0090's 200 items, then new200 (resume-safe by item id), rows -> /SSD/actquant_rloop/E-0097/raw/Tc_<pickkey>_{e90,new200}.jsonl. smoke: 2 items, cap 256 -> /SSD/actquant_rloop/E-0097/smoke7/.
# pickkey: 1_uniform (runs as the kv2 arm: reuse exec_6 rows, nothing to launch), 2_knap_short_kl, 3_grid_short_kl, 4_knap_long, 6_progressive.
K=$1; P=$E97/results/picks/Tc_$K.json; ARM=pick; [ "$K" = 6_progressive ] && ARM=pg
if [ "$2" = smoke ]; then
  python -u $E97/code/run97m.py --arm $ARM --pick $P --name Tc_$K --out /SSD/actquant_rloop/E-0097/smoke7 --sel smoke --nitems 2 --cap 256 --B 2 || exit $?
  exit 0
fi
R=/SSD/actquant_rloop/E-0097/raw
python -u $E97/code/run97m.py --arm $ARM --pick $P --name Tc_$K --out $R --sel all --tag _e90 || exit $?
python -u $E97/code/run97m.py --arm $ARM --pick $P --name Tc_$K --out $R --sel all --items $E97/results/items/new200.json --tag _new200 || exit $?
