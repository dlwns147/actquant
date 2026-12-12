#!/bin/bash
# exec_13 acceptance / speed chain for engine98i (ONE GPU, sequential). bash $E98C/accept13.sh <out_root> <part> [part ...]
# parts:
#   smoke        U2 teacher-forced 64 tokens (ref + new), known U2 (KV oracle, 2 items x 200), known S3 (state oracle, 1 x 64), prof new U2 L0 1024 P 8
#   smoke2       after the GDN / attention / sampler changes: U2 teacher-forced 64, prof new U2, known S2 and Sb (64)
#   tf:<case>    acc13 ref + new, 8 items x 1,024 (cases U2 U3 U4 A3 S2 S3 Sb)
#   known:<case> stored == codec oracle on engine98i: U2 / A3 -> test98f known (KV), S2 / S3 / Sb -> test98g known (state); 700 tokens
#   prof:<eng>:<case>:<L0>[:<MF>]  prof13 (eng ref | new); MF sets E93_MF for that run
#   m8k:<eng>:<row>  100 E-0090 items at cap 8,192: eng new = packed98i, ref = packed98g; rows A1 (= U2) | S2_GGA_PW
# Exit code = worst part.
O=$1; shift; rc=0; C=$E98C; A="python -u $C/acc13.py"; R98=$E98/results/freeze_s2/rows.json,$E98/results/freeze_s3/rows.json,$E98/results/freeze_s4/rows.json
for p in "$@"; do
  echo "PART $p $(date +%s)"
  IFS=: read -r k a b c d <<< "$p"
  case $k in
    smoke) $A ref U2 $O/smoke 64 || rc=1; $A new U2 $O/smoke 64 || rc=1
           python -u $C/t98i.py test98f.py known U2 $O/smoke/known 200 || rc=1
           python -u $C/t98i.py test98g.py known S3 $O/smoke/known 64 || rc=1
           python -u $C/prof13.py new U2 $O/smoke/prof 1024 8 || rc=1;;
    tf) $A ref $a $O/acc 1024 || rc=1; $A new $a $O/acc 1024 || rc=1;;
    known) case $a in U2|A3) T=test98f.py;; *) T=test98g.py;; esac
           python -u $C/t98i.py $T known $a $O/acc/known 700 || rc=1;;
    prof) E93_MF=${d:-128} python -u $C/prof13.py $a $b $O/prof $c 24 || rc=1;;
    m8k) if [ $a = new ]; then P=packed98i.py; else P=packed98g.py; fi
         python -u $C/$P --row $b --rows-json $R98 --out $O/m8k/$a --sel smoke --nitems 100 --cap 8192 || rc=1;;
    smoke2) $A ref U2 $O/smoke2 64 || rc=1; $A new U2 $O/smoke2 64 || rc=1
            python -u $C/prof13.py new U2 $O/smoke2/prof 1024 8 || rc=1
            python -u $C/t98i.py test98g.py known S2 $O/smoke2/known 64 || rc=1
            python -u $C/t98i.py test98g.py known Sb $O/smoke2/known 64 || rc=1;;
    cmpacc) python -u $C/cmp13.py acc $O/acc || rc=1;;
    m8kcmp) python -u $C/cmp13.py math8k $O/m8k U2 $O/m8k/new/A1.jsonl /SSD/actquant_rloop/E-0100/raw98g/K2_e90.jsonl 8192 || rc=1
            python -u $C/cmp13.py math8k $O/m8k S2 $O/m8k/new/S2_GGA_PW.jsonl $O/m8k/ref/S2_GGA_PW.jsonl 8192 || rc=1;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
exit $rc
