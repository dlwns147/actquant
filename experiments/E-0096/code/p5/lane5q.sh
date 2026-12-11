#!/bin/bash
# lane5q.sh <run_id> <gpu> <out> <par> <state,kv,idx>...: ONE detached job; tf5.py processes through a queue of <par> parallel workers (xargs -P), full traces.
RID=$1; G=$2; O=$3; PAR=$4; shift 4; mkdir -p $O
L=$O/queue_$RID.txt; : > $L; for x in "$@"; do echo $x >> $L; done
C="cat $L | xargs -P $PAR -I{} bash -c 'x={}; st=\${x%%,*}; r=\${x#*,}; kv=\${r%%,*}; i=\${r#*,}; n=\${st}_\${kv}__\$i; sleep \$((RANDOM % 60)); python -u \$E96/code/p5/tf5.py --var hf_one --state \$st --kv \$kv --idx \$i --tag _\${st}_\${kv}__\$i --out $O > $O/\$n.log 2>&1; sleep 1'; rc=0; for x in \$(cat $L); do st=\${x%%,*}; r=\${x#*,}; kv=\${r%%,*}; i=\${r#*,}; [ -f $O/hf_one_\${st}_\${kv}__\$i.pt ] || rc=1; done; (exit \$rc)"
bash /SSD/actquant_rloop/work/rloop/experiments/E-0096/code/job.sh "$RID" "$G" "$C"
