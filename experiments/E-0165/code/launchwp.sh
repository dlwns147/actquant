R=/SSD/actquant_rloop/E-0165; cd $R; cp /SSD/actquant_rloop/E-0155/code/strided128_p155.py $R/code/strided128_p155.py; sha256sum $R/code/strided128_p155.py /SSD/actquant_rloop/E-0155/code/strided128_p155.py | cut -c1-20
grep -v "^BEq8\|^BCw\|^BMSE" plans/plans.txt | sed "s#=plans/#=/SSD/actquant_rloop/E-0165/plans/#" > plans/plans_panel.txt; mapfile -t P < <(echo "F32=x=0"; cat plans/plans_panel.txt); echo "cells ${#P[@]}"
for w in 0 1 2 3 4 5 6; do
  A=(); for k in 0 1 2; do l=${P[$((w*3+k))]}; [ -n "$l" ] && A+=("$l"); done
  G=$w; u=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ "$u" -lt 100 ] || { echo "gpu$G busy"; continue; }
  echo "{\"run_id\": \"E-0165-p2-wp-w$w\", \"event\": \"submitted\", \"t\": $(date +%s), \"gpu\": $G, \"cells\": \"${A[*]%%=*}\", \"eta\": \"$(date -d '+12 min' +%H:%M)\"}" >> $R/jobs.jsonl
  CUDA_VISIBLE_DEVICES=$G setsid nohup bash -c "echo START \$(date +%s); bash $R/code/p165f.sh w$w ${A[*]}; rc=\$?; echo EXIT \$rc \$(date +%s); echo \"{\\\"run_id\\\": \\\"E-0165-p2-wp-w$w\\\", \\\"event\\\": \\\"end\\\", \\\"rc\\\": \$rc, \\\"t\\\": \$(date +%s)}\" >> $R/jobs.jsonl" > $R/logs/wp_w$w.log 2>&1 < /dev/null &
  echo launched w$w "${A[*]%%=*}"
done
