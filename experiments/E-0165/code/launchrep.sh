R=/SSD/actquant_rloop/E-0165; PLAN=/SSD/actquant_rloop/E-0128/p73/conv/plan_HX1017.pt; mkdir -p $R/out/rep
for G in 0 1 2 3 4 5 6 7; do
  u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' ')
  if [ "$u" -ge 100 ]; then echo "gpu$G busy $u"; continue; fi
  LAY="$G,$((G+8)),$((G+16))"
  echo "{\"run_id\": \"E-0165-p2-rep-g$G\", \"event\": \"submitted\", \"t\": $(date +%s), \"gpu\": $G, \"layers\": \"$LAY\", \"eta\": \"$(date -d '+10 min' +%H:%M)\"}" >> $R/jobs.jsonl
  setsid nohup bash $R/code/runrep165.sh $G $LAY $R/out/rep $PLAN > $R/logs/rep_g$G.log 2>&1 < /dev/null &
  echo launched $G $LAY
done
