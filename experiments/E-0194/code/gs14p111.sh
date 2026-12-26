#!/bin/bash
# gs14p111.sh GPU PART...: = gs14p108.sh for run111.sh: parts one after another on one gs14 GPU (container aqrl_e187, ours; refuses a busy GPU); brings back the log and E-0191/out/f/{s111_smoke,p111_PART}.npz; files already here are kept (said when so). Env B is passed on
# gs14p111.sh send: code, spec, plans and constants gs14 lacks (nothing there is overwritten; a differing file is named)
F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -F $F gs02-gs14"; RC=/SSD/actquant_rloop/e185/rloop; R=/SSD/actquant_rloop/e185/assets; L=/login2-data/leesangjun/SJ/actquant/rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
if [ "${1:-}" = send ]; then
 put() { ( cd $1; ls -d $3 2>/dev/null | tar cf - -T - ) | $S "tar xf - -C $2 --skip-old-files"; ( cd $1; md5sum $(ls -d $3 2>/dev/null) ) | $S "cd $2 && md5sum -c --quiet" && echo "$2 ok" || rc=1; }
 put $L $RC "$(cd $L; echo experiments/E-0194/code/{run111.sh,inject111.py,price102.py,price103.py,grad194.py})"
 put $D $R "$(cd $D; echo E-0191/out/coef/P75_const.npz E-0191/specs/n110_I7.json E-0194/{I7,H7}.pt E-0183/plans/HX1017.pt)"; exit $rc; fi
G=$1; shift; S="ssh -n -F $F gs02-gs14"
for j in "$@"; do l=logs/f_p111_$j.log; [ $j = smoke ] && o=E-0191/out/f/s111_smoke.npz || o="E-0191/out/f/p111_$j.npz"
 $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1 ${B:+B=$B} ; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run111.sh $j'"; r=$?
 for f in E-0191/$l $o; do ls $D/$f >/dev/null 2>&1 && echo "NOTE $D/$f was here before: kept, the new one stays on gs14"; done
 $S "cd $R && tar cf - \$(ls -d E-0191/$l $o 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $j rc $r"; sleep 3; done; exit $rc
