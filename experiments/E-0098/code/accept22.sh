#!/bin/bash
# exec_22 acceptance chain for engine98x (ONE GPU, sequential). bash $E98C/accept22.sh <out_root> <part> [part ...]
#   sknown:<arm>   (a) test15 known on engine98x (check=True: codec oracle on v4's pre-encode O' of the same input + bitwise vs v4 clone), 2 items x 512
#   tfs:<arm>      (b) acc15 new <S5|K2S5> forced to exec_15's engine98j reference tokens (engine98u: S5 98.58, K2S5 98.28 %)
#   m8k:<arm>      (c) run98x on E-0100 short200 items 0-99, cap 8,192 -> $O/m8k/<arm>.jsonl
# E98X_NW etc. from the environment; output names carry the suffix $SFX (e.g. _nw2).
O=$1; shift; rc=0; C=$E98C; export E98_KVG=128; S=${SFX:-}; mkdir -p $O/sknown$S $O/acc_s$S
for c in S5 K2S5; do ln -sf /SSD/actquant_rloop/E-0098/x15/acc2/acc/ref_$c.pt $O/acc_s$S/ref_$c.pt; done
for p in "$@"; do
  echo "PART $p $(date +%s)"; IFS=: read -r k a <<< "$p"
  case $k in
    sknown) E98X_XCMP_OUT=$O/sknown$S/xcmp_$a.json E93_MF=128 python -u $C/t98x.py test15.py known $a $O/sknown$S ${NTOK:-256} 2 || rc=1;;
    tfs) E93_MF=128 python -u $C/t98x.py acc15.py new $a $O/acc_s$S 1024 || rc=1;;
    m8k) E93_MF=512 python -u $C/run98x.py --row $a --out $O/m8k$S --items /SSD/actquant_rloop/E-0100/short200.json --n 100 --cap 8192 || rc=1;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
echo "ACCEPT_END rc $rc"; exit $rc
