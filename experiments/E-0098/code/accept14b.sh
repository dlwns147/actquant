#!/bin/bash
# exec_14 v4 (ring kernel, 2 parts per row and head, num_stages 1): unit, (b) packed engine98j forced to the fake-g128 refs of the v1 chain (copied to acc_v4), (c) prof.
O=/SSD/actquant_rloop/E-0098/x14; C=${E98C:-$E98/code}; rc=0; export E98_KVG=128
mkdir -p $O/acc_v4; cp -n $O/acc/ref_U2.pt $O/acc/ref_U4.pt $O/acc_v4/
echo "PART unit $(date +%s)"; python -u $C/test14.py unit none $O/unit_v4 || rc=1
for c in U2 U4; do echo "PART tf:$c $(date +%s)"; python -u $C/t98j.py acc13.py new $c $O/acc_v4 1024 || rc=1; done
for L in 1024 16384; do echo "PART prof:$L $(date +%s)"; python -u $C/t98j.py prof13.py new U2 $O/prof_kvg128v4 $L 24 || rc=1
  E98_KVG=32 python -u $C/prof13.py new U2 $O/prof_kvg32v4 $L 24 || rc=1; done   # same machine: engine98i at g32
echo "PART_END all $(date +%s) rc $rc"; exit $rc
