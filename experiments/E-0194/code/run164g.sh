#!/bin/bash
# run164g.sh PART... (s0_0-2 = smoke, then checked): run164h.sh on a 46 GB card: one text a batch and one switch time a pass (its own header names this way); parts as there -> E-0191/out/f/p164h_PART_S.npz
C=$(cd "$(dirname "$0")" && pwd); rc=0
for j in "$@"; do for s in 6144 4224 1152; do S=$s B=1 TAG=$s bash $C/run164h.sh $j || rc=1; done; [ $rc = 0 ] && python3 $C/mrg164.py $j && [ $j = s0_0-2 ] && { python3 $C/chk164h.py /SSD/actquant_rloop/E-0191/out/f/p164h_$j.npz || rc=1; }; done; exit $rc
