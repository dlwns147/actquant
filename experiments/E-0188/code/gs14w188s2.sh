#!/bin/bash
# gs14w188s2.sh W GA GB   : step-2 jobs of stratum W (T | S) on gs14 GPUs GA, GB (container aqrl_e188, run188s2.sh refuses a busy GPU):
#   s2HX_W on GA first (its EX log-probs are the common reference of the funded jobs), then s2DPF_W on GA and s2DPR_W on GB in parallel.
# gs14w188s2.sh smoke G   : smHX, then smDPF, smDPR on G (c001, W 64; pipeline + allocation check, not scored).
# Outputs + logs copied back to /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0188 (log-prob .pt files stay on gs14); events in jobs.jsonl.
S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0188
C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0188; J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0188/jobs.jsonl; mkdir -p $C
ev() { echo "{\"run_id\": \"E-0188-gs14-$1\", \"event\": \"$2\", \"where\": \"gs14 gpu $3\", \"gpu\": \"NVIDIA L40S\"$4, \"at\": \"$(date -Iseconds)\"}" >> $J; }
back() { $S "cd $R && tar cf - --exclude='*.pt' out/$1.jsonl* logs/$1.log 2>/dev/null" | tar xf - -C $C; }
job() { local t=$1 g=$2 s=$(date +%s); ev $t started $g ""; $S "docker exec aqrl_e188 bash /SSD/actquant_rloop/E-0188/code/run188s2.sh $t $g"; local rc=$?
        back $t; ev $t done $g ", \"rc\": $rc, \"wall_s\": $(( $(date +%s) - s ))"; return $rc; }
if [ "$1" = smoke ]; then
  job smHX $2 || exit $?; job smDPF $2; r1=$?; job smDPR $2; r2=$?; [ $r1 = 0 ] && [ $r2 = 0 ]; exit $?
fi
W=$1; GA=$2; GB=$3
job s2HX_$W $GA || exit $?
job s2DPF_$W $GA & p1=$!; job s2DPR_$W $GB & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?
[ $r1 = 0 ] && [ $r2 = 0 ]
