#!/bin/bash
# exec_14 acceptance / speed chain for engine98j (ONE GPU, sequential). bash $E98C/accept14.sh <out_root> <part> [part ...]
#   tf:<case>       (b) fake-g128 reference (acc14.py, gen98.FakeEngine) + packed engine98j forced to its tokens (acc13 new via t98j), 8 items x 1,024
#   prof:<kvg>:<case>:<L0>  (c) prof13 new (engine98i at kvg 32 / engine98j at kvg 128), B = MF = 128, L0 context
# Exit code = worst part.
O=$1; shift; rc=0; C=$E98C
for p in "$@"; do
  echo "PART $p $(date +%s)"
  IFS=: read -r k a b c <<< "$p"
  case $k in
    tf) E98_KVG=128 python -u $C/acc14.py $a $O/acc 1024 || rc=1
        E98_KVG=128 python -u $C/t98j.py acc13.py new $a $O/acc 1024 || rc=1;;
    prof) if [ $a = 32 ]; then E98_KVG=32 python -u $C/prof13.py new $b $O/prof_kvg32 $c 24 || rc=1
          else E98_KVG=$a python -u $C/t98j.py prof13.py new $b $O/prof_kvg$a $c 24 || rc=1; fi;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
exit $rc
