#!/bin/bash
# exec_9 launch: 7 chains (one gs15 GPU each; job9.sh refuses a busy GPU) over the 14 packed rows: {A3, A2, A5, S2, S3, S4} x {e90, new200} + (A3, A2, A5 first). Rows resume by item id.
# Run on the cluster; every job is started inside container aqrl_main on gs15. A6 (over tier), S1 (no packed path): not run, see report "exec_9".
set -u
P=/SSD/actquant_rloop/work/e98_code/code/packed98.py; R=/SSD/actquant_rloop/work/rloop/experiments/E-0098/results; OUT=/SSD/actquant_rloop/E-0098/x9/rows
J2=$R/freeze_s2/rows.json,$R/freeze_s3/rows.json; J4=$R/freeze_s4/rows.json; N200='$E97/results/items/new200.json'
run() { # row rowsjson set(e90|new200)
  local it=''; [ "$3" = new200 ] && it="--items $N200"
  echo "python -u $P --row $1 --rows-json $2 --out $OUT/$3 --sel all $it"; }
chain() { # run_id gpu cmd1 cmd2 : two rows in sequence, exit = max rc
  local c="($3; r1=\$?; $4; r2=\$?; exit \$((r1>r2?r1:r2)))"
  ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec aqrl_main bash /SSD/actquant_rloop/work/e98_code/code/job9.sh $1 $2 '$c'"; }
chain E-0098-x9-c1 0 "$(run A3 $J2 e90)"  "$(run S3_GGA44 $J2 e90)"
chain E-0098-x9-c2 1 "$(run A3 $J2 new200)" "$(run S3_GGA44 $J2 new200)"
chain E-0098-x9-c3 2 "$(run A2 $J2 e90)"  "$(run A5 $J2 new200)"
chain E-0098-x9-c4 4 "$(run A2 $J2 new200)" "$(run S2_GGA_PW $J2 e90)"
chain E-0098-x9-c5 5 "$(run A5 $J2 e90)"  "$(run S2_GGA_PW $J2 new200)"
chain E-0098-x9-c6 6 "$(run S4_HybridQuant $J4 e90)" "true"
chain E-0098-x9-c7 7 "$(run S4_HybridQuant $J4 new200)" "true"
