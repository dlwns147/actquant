#!/bin/bash
# exec_19 acceptance chain for engine98u (ONE GPU, sequential). bash $E98C/accept19.sh <out_root> <part> [part ...]
#   known:<case>      (a) KV: test14 known <U2|U3|U4> (stored K / V == g128 codec oracle, 2 items x 700) via t98u
#   sknown:<arm>      (a) state: test15 known <S5|K2S5|K3S5> (check=True: stored codes / PW queue == codec oracle of the kernel's own
#                         pre-encode state; KV path engine98t), 2 items x 512, via t98u
#   tfkv:<case>       (b) acc13 new <U2|U4> forced to exec_14's fake-g128 reference tokens (engine98j: U2 99.04 / U4 99.16 %)
#   tfs:<arm>         (b) acc15 new <S5|K2S5> forced to exec_15's engine98j reference tokens (x15/acc2/acc/ref_*.pt; engine98k: S5 98.47, K2S5 98.13 %)
#   m8k:<arm>         (c) run98u on E-0100 short200 items 0-99, cap 8,192 -> $O/m8k/<arm>.jsonl (vs vLLM fake x17/prod <arm>_short200 at 8K)
O=$1; shift; rc=0; C=$E98C; export E98_KVG=128; mkdir -p $O/acc $O/acc_s
for c in U2 U4; do ln -sf /SSD/actquant_rloop/E-0098/x14/acc/ref_$c.pt $O/acc/ref_$c.pt; done
for c in S5 K2S5; do ln -sf /SSD/actquant_rloop/E-0098/x15/acc2/acc/ref_$c.pt $O/acc_s/ref_$c.pt; done
for p in "$@"; do
  echo "PART $p $(date +%s)"; IFS=: read -r k a <<< "$p"
  case $k in
    known) E93_MF=128 python -u $C/t98u.py test14.py known $a $O/known 700 || rc=1;;
    sknown) E93_MF=128 python -u $C/t98u.py test15.py known $a $O/sknown 512 2 || rc=1;;
    tfkv) E93_MF=128 python -u $C/t98u.py acc13.py new $a $O/acc 1024 || rc=1;;
    tfs) E93_MF=128 python -u $C/t98u.py acc15.py new $a $O/acc_s 1024 || rc=1;;
    m8k) E93_MF=512 python -u $C/run98u.py --row $a --out $O/m8k --items /SSD/actquant_rloop/E-0100/short200.json --n 100 --cap 8192 || rc=1;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
echo "ACCEPT_END rc $rc"; exit $rc
