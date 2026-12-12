#!/bin/bash
# exec_15 test / acceptance / speed chain for engine98k (ONE GPU, sequential). bash $E98/code/accept15.sh <out_root> <part> [part ...]
#   known:<arm>:<ntok>[:<nit>]   oracle (a): test15 known (check=True)
#   cmp:<arm>:<ntok>[:<nit>]     same-input engine98j vs engine98k per decode call (E98K_CMP=1)
#   tf:<arm>[:<ntok>]            (b) engine98j (E98K=0) samples 8 items x ntok -> ref; engine98k forced to its tokens (B8 + mix) (acc15)
#   prof:<j|k>:<arm>:<L0>[:<MF>[:<NW>]] (speed) prof15 on engine98j (E98K=0) or engine98k, B = MF rows, context L0, fused-kernel num_warps NW
#   op:<arm>:<L0>               engine98k CUDA op tables per tier (graph off, torch profiler) -> $O/op/op_k_<arm>_m<m>.txt
#   m8k:<j|k>:<arm>              (c) run100k --sel smoke --nitems 100 --cap 8192 (E-0090 items 0-99) -> $O/m8k/<arm>_<j|k>.jsonl
# Exit code = worst part. Code from $E98C (default $E98/code).
O=$1; shift; rc=0; C=${E98C:-$E98/code}; export E98_KVG=128
for p in "$@"; do
  echo "PART $p $(date +%s)"
  IFS=: read -r k a b c d e <<< "$p"
  case $k in
    known) python -u $C/test15.py known $a $O/known $b ${c:-4} || rc=1;;
    cmp) E98K_CMP=1 python -u $C/test15.py cmp $a $O/cmp $b ${c:-4} || rc=1;;
    tf) E98K=0 python -u $C/acc15.py ref $a $O/acc ${b:-1024} || rc=1
        E98K=1 python -u $C/acc15.py new $a $O/acc ${b:-1024} || rc=1;;
    prof) if [ $a = j ]; then K=0; else K=1; fi
          E98K=$K E93_MF=${d:-128} E98K_NW=${e:-8} python -u $C/prof15.py $a $b $O/prof${e:+_nw$e} $c 24 || rc=1;;
    op) E98K=1 E13_PROF=1 E93_MF=128 python -u $C/prof15.py k $a $O/op $b 24 || rc=1;;
    m8k) if [ $a = j ]; then K=0; else K=1; fi
         E98K=$K python -u $C/run100k.py --row $b --name ${b}_$a --out $O/m8k --sel smoke --nitems 100 --cap 8192 || rc=1;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
exit $rc
