#!/bin/bash
# exec_22 queued parts (inside aqrl_main, detached): bash q22.sh <acc|prof> -> wait20.sh waiter (first free of the candidate GPUs, < 1 GiB, polls 60 s, 2 h max)
C=/SSD/actquant_rloop/work/e98u_code/code; O=/SSD/actquant_rloop/E-0098/x22
case $1 in
  acc) bash $C/wait20.sh E-0098-x22-acc2 "0 1 5" "export E98X_XCMP_OUT=$O/smoke2/xcmp.json; E93_MF=128 python -u $C/t98x.py test15.py known K2S5 $O/smoke2 48 2; unset E98X_XCMP_OUT; bash $C/accept22.sh $O sknown:K2S5 tfs:K2S5; SFX=_nw2 E98X_NW=2 bash $C/accept22.sh $O sknown:K2S5; bash $C/accept22.sh $O tfs:S5 sknown:S5 sknown:K3S5 m8k:K2S5" 7200;;
  prof) sleep 200; bash $C/wait20.sh E-0098-x22-prof "5 0 1" "mkdir -p $O/op/x $O/op/u; E93_MF=512 E13_PROF=1 python -u $C/t98x.py prof16.py new S2 $O/op/x 2048 8; E93_MF=512 E13_PROF=1 python -u $C/t98u.py prof16.py new U4 $O/op/u 2048 8; E93_MF=512 E13_PROF=1 python -u $C/t98u.py prof16.py new S2 $O/op/u 2048 8" 7200;;
  xs5) sleep 100; bash $C/wait20.sh E-0098-x22-xs5 "1 5 0" "E93_MF=512 python -u $C/run98x.py --row S5 --name S5 --out $O/bench/x --items /SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json,/SSD/actquant_rloop/work/rloop/experiments/E-0097/results/items/new200.json,/SSD/actquant_rloop/E-0100/short200.json --n 512 --cap 16384 --window 600 --no-rows" 7200;;
esac
