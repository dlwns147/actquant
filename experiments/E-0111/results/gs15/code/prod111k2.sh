#!/bin/bash
# E-0111 exec_4: seed k = 2 for all five arms on the eligible items (MATH 8-16K binding + secondaries in eligible111.json), one shard per GPU.
#   bash prod111k2.sh <shard i/n> ; rows -> $X111/prod2k2_s<i> (separate dirs: no second writer on the k = 0/1 files). Seeds 64000 + idx + 2.
set -u; cd $X111
SH=$1; T=${SH%%/*}; OUT=$X111/prod2k2_s$T
P=$X111/items/pool111_math.json,$X111/items/pool111_zebra.json; IDS=$X111/items/eligible111.json; PM=$E111C/reservation_pm.json
for st in K3S5 K2 PK LS LSPpm; do
  case $st in
    K3S5|K2|LS) python $E111C/run111b.py --arm $st --k 2 --shard $SH --items $P --ids-file $IDS --out $OUT > $X111/logs/k2_${st}_s$T.log 2>&1;;
    PK) python $E111C/run111b.py --arm PK --k 2 --shard $SH --pm $PM --items $P --ids-file $IDS --out $OUT > $X111/logs/k2_PK_s$T.log 2>&1;;
    LSPpm) python $E111C/run111b.py --arm LSP --k 2 --shard $SH --pm $PM --tag pm --items $P --ids-file $IDS --out $OUT > $X111/logs/k2_LSPpm_s$T.log 2>&1;;
  esac
  echo "STEP $st rc $?"
done
