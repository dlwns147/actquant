#!/bin/bash
# exec_16 acceptance chain for engine98t (ONE GPU, sequential). bash $E98C/accept16.sh <out_root>
#   (a) known U2 / U4 (test14 known via t98t: stored K / V == g128 codec oracle, 2 items x 700)
#   (b) acc13 new U2 / U4 via t98t, forced to exec_14's fake-g128 reference tokens (ref_*.pt symlinked from x14/acc); engine98j's own
#       numbers vs the same reference are in report exec_14 (U2 99.04 %, U4 99.16 %)
#   (c) 100-item cap-8K MATH smoke: run98t R and K2 on E-0100 short200 items 0-99 (rows), scored against raw98j R / K2 short200
O=$1; rc=0; C=$E98C; mkdir -p $O/acc; for c in U2 U4; do ln -sf /SSD/actquant_rloop/E-0098/x14/acc/ref_$c.pt $O/acc/ref_$c.pt; done
for c in U2 U4; do echo "PART known:$c $(date +%s)"; python -u $C/t98t.py test14.py known $c $O/known 700 || rc=1; done
for c in U2 U4; do echo "PART tf:$c $(date +%s)"; python -u $C/t98t.py acc13.py new $c $O/acc 1024 || rc=1; done
for a in K2 R; do echo "PART m8k:$a $(date +%s)"; E93_MF=512 python -u $C/run98t.py --row $a --out $O/m8k --items /SSD/actquant_rloop/E-0100/short200.json --n 100 --cap 8192 || rc=1; done
echo "ACCEPT_END rc $rc"; exit $rc
