#!/bin/bash
# exec_14 smoke of the production runner run100j (engine98j, KV g128): 2 items at cap 512 for K2Sb (e90) and K3S5 (short200).
# bash $E98C/smoke14.sh <out_dir>   (inside aqrl_main, env_x14.sh sourced)
O=$1; rc=0
E98_KVG=128 E98I_ANYCAP=1 python -u $E98C/run100j.py --row K2Sb --name K2Sb_smoke --out $O --sel smoke --nitems 2 --cap 512 || rc=1
E98_KVG=128 E98I_ANYCAP=1 python -u $E98C/run100j.py --row K3S5 --name K3S5_smoke --out $O --sel smoke --nitems 2 --cap 512 --items /SSD/actquant_rloop/E-0100/short200.json || rc=1
exit $rc
