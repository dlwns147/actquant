R=/SSD/actquant_rloop/E-0165; cp /SSD/actquant_rloop/E-0154/code/grad154.py $R/code/grad154.py
for pair in "0 0 8" "1 1 9" "2 2 10" "3 3 11" "4 4" "5 5" "6 6" "7 7"; do
  set -- $pair; G=$1; shift; LIST="$*"
  u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' ')
  if [ "$u" -ge 100 ]; then echo "gpu$G busy $u"; continue; fi
  echo "{\"run_id\": \"E-0165-p2-grad-g$G\", \"event\": \"submitted\", \"t\": $(date +%s), \"gpu\": $G, \"traces\": \"$LIST\", \"eta\": \"$(date -d '+12 min' +%H:%M)\"}" >> $R/jobs.jsonl
  setsid nohup bash $R/code/rung165.sh $G "$LIST" > $R/logs/grad_g$G.log 2>&1 < /dev/null &
  echo launched $G "$LIST"
done
