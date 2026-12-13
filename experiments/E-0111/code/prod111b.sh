#!/bin/bash
# E-0111 exec_2 production on ONE GPU (vLLM env111): bash prod111b.sh <step> [<step> ...]; rows -> $X111/prod2 (new pools) / $X111/prod2e1 (exec_1 items)
#   K3S5 | K2 | LS        new eligible items (items/eligible111.json), seeds 64000 + idx + k, k 0 / 1
#   PK                    new eligible items, PM-KVQ thresholds (--pm code/reservation_pm.json; = exec_1 uniform PK, all F = 2)
#   LSPpm                 new eligible items, arm 5 with the PM-KVQ block allocation (rows arm LSP_pm)
#   LSPpm_e1              exec_1's MATH + Zebra items (items/exec1_ids.json), arm 5 PM-KVQ (exec_1 ran the uniform stand-in there)
#   pmcheck               2 long exec_1 MATH items, k 0: LSP uniform vs LSP PM in one harness (cmp_pm111.py: identical before 9,728 total tokens)
set -u; cd $X111
P=$X111/items/pool111_math.json,$X111/items/pool111_zebra.json; E1=/SSD/actquant_rloop/E-0100/short200.json,/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json,/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/zebra.json
PM=$E111C/reservation_pm.json
for st in "$@"; do
  case $st in
    K3S5|K2|LS) python $E111C/run111b.py --arm $st --items $P --ids-file $X111/items/eligible111.json --out $X111/prod2 > $X111/logs/p2_$st.log 2>&1;;
    PK) python $E111C/run111b.py --arm PK --pm $PM --items $P --ids-file $X111/items/eligible111.json --out $X111/prod2 > $X111/logs/p2_PK.log 2>&1;;
    LSPpm) python $E111C/run111b.py --arm LSP --pm $PM --tag pm --items $P --ids-file $X111/items/eligible111.json --out $X111/prod2 > $X111/logs/p2_LSPpm.log 2>&1;;
    LSPpm_e1) python $E111C/run111b.py --arm LSP --pm $PM --tag pm --items $E1 --ids-file $X111/items/exec1_ids.json --out $X111/prod2e1 > $X111/logs/p2_LSPpm_e1.log 2>&1;;
    pmcheck) python $E111C/run111b.py --arm LSP --pm $PM --tag pmchk --items $E1 --ids-file $X111/items/pmcheck_ids.json --k 0 --out $X111/pmcheck > $X111/logs/pmcheck_pm.log 2>&1 &&
             python $E111C/run111b.py --arm LSP --tag unichk --items $E1 --ids-file $X111/items/pmcheck_ids.json --k 0 --out $X111/pmcheck > $X111/logs/pmcheck_uni.log 2>&1 &&
             python $E111C/cmp_pm111.py $X111/pmcheck > $X111/pmcheck/cmp.json;;
  esac
  echo "STEP $st rc $?"
done
