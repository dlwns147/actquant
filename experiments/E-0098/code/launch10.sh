#!/bin/bash
# exec_10: re-run EVERY E-0098 row on engine98f (code/packed98f.py): rows A0 A1 A2 A3 A5 S2 S3 S4 fp x item sets e90, new200 = 18 runs.
# Same engine, same Tmax (34,304), cap 32,768, per-item seeds, largest B that fits (multiple of MF; at most the 200 items).
# MF 128 for every row except A0 / fp (BF16 KV, 1.14 GB per slot: MF 64).
#   bash code/launch10.sh push                  copy code/ to gs15 /SSD/actquant_rloop/work/e98f_code/code (once; never into e98_code, exec_9 uses it)
#   bash code/launch10.sh slurm <ROW> <SET>     one Slurm RTXPro6000 job (code/sjob.sh rtx)
#   bash code/launch10.sh gs15 <GPU> <ROW> <SET> one job in aqrl_main on gs15 GPU <GPU> (job10.sh refuses a GPU with a process or >= 1 GB used)
#   bash code/launch10.sh plan                  print the 18 (ROW, SET) pairs, longest first
# Outputs (container path, both venues): /SSD/actquant_rloop/E-0098/x10/rows/<SET>/<ROW>.jsonl + timing_<ROW>.jsonl. Rows resume by item id.
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
R=/SSD/actquant_rloop/work/rloop/experiments/E-0098/results; OUT=/SSD/actquant_rloop/E-0098/x10/rows
cmd() { # ROW SET [code dir]
  local row=$1 set=$2 C=${3:-'$E98/code'} J='' mf='' it=''
  case $row in A2|A3|A5|S2_GGA_PW) J="--rows-json $R/freeze_s2/rows.json";; S3_GGA44) J="--rows-json $R/freeze_s3/rows.json";; S4_HybridQuant) J="--rows-json $R/freeze_s4/rows.json";;
    A0|fp) mf='E93_MF=64 ';; A1) ;; *) echo "row?" >&2; exit 1;; esac
  [ "$set" = new200 ] && it='--items $E97/results/items/new200.json'
  echo "${mf}python -u $C/packed98f.py --row $row $J --out $OUT/$set --sel all $it"; }
case $1 in
  push) rsync -a --delete --exclude __pycache__ -e "ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none" $X/code/ gs02-gs15:/SSD/actquant_rloop/work/e98f_code/code/;;
  slurm) bash $X/code/sjob.sh E-0098-x10-$2-$3 rtx "$(cmd $2 $3)";;
  gs15) $SSH "docker exec aqrl_main bash /SSD/actquant_rloop/work/e98f_code/code/job10.sh E-0098-x10-$3-$4 $2 '$(cmd $3 $4 /SSD/actquant_rloop/work/e98f_code/code)'";;
  plan) for r in S2_GGA_PW S3_GGA44 A3 A2 A5 S4_HybridQuant A1 A0 fp; do for s in e90 new200; do echo "$r $s"; done; done;;
  *) echo "push | slurm ROW SET | gs15 GPU ROW SET | plan"; exit 1;;
esac
