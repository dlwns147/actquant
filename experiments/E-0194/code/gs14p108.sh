#!/bin/bash
# gs14p108.sh GPU PART...: run108.sh PART one after another on one gs14 GPU (container aqrl_e187, ours; refuses a busy GPU) = gs14x.sh, but brings back what step 108 writes: the log, E-0191/out/f/{s108_smoke,p108_PART}.npz, or E-0194/b/n108_*.jsonl*. A part run again needs its old copy here moved first (existing files are kept; said when so). Env B, OPEN, LG are passed on
# gs14p108.sh send: code, specs and constants gs14 lacks (existing files there are never overwritten; a differing one is named)
F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -F $F gs02-gs14"; RC=/SSD/actquant_rloop/e185/rloop; R=/SSD/actquant_rloop/e185/assets; L=/login2-data/leesangjun/SJ/actquant/rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
if [ "${1:-}" = send ]; then
 put() { ( cd $1; ls -d $3 2>/dev/null | tar cf - -T - ) | $S "tar xf - -C $2 --skip-old-files"; ( cd $1; md5sum $(ls -d $3 2>/dev/null) ) | $S "cd $2 && md5sum -c --quiet" && echo "$2 ok" || rc=1; }
 put $L $RC "$(cd $L; echo experiments/E-0194/code/{run108.sh,runaway108.py,read108.py,price102.py,price103.py,grad194.py,mix70.py,panel103.py,replay104.py,sw194.py} experiments/E-0187/code/replay187.py experiments/E-0187/code/replay187d.py)"
 put $D $R "$(cd $D; echo E-0191/out/coef/P75_const.npz E-0191/specs/r104_{0,1}.json E-0191/specs/n108_U4{A,B}.json E-0191/out/coef/P108_U4{A,B}_cmp.npz E-0194/U4{A,B}.pt)"; exit $rc; fi
G=$1; shift; S="ssh -n -F $F gs02-gs14"
for j in "$@"; do case $j in n108_*) l=logs/$j.log; o="E-0194/b/$j.jsonl*";; smoke) l=logs/f_p108_$j.log; o=E-0191/out/f/s108_smoke.npz;; *) l=logs/f_p108_$j.log; o="E-0191/out/f/p108_$j.npz";; esac
 $S "docker exec aqrl_e187 bash -c 'u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ \$u -lt 100 ] || { echo GPU $G busy \$u; exit 3; }; cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1 ${B:+B=$B} ${OPEN:+OPEN=$OPEN} ${LG:+LG=$LG}; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/run108.sh $j'"; r=$?
 for f in E-0191/$l $o; do ls $D/$f >/dev/null 2>&1 && echo "NOTE $D/$f was here before: kept, the new one stays on gs14"; done
 $S "cd $R && tar cf - \$(ls -d E-0191/$l $o 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $j rc $r"; sleep 3; done; exit $rc
