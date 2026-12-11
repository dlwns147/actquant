#!/bin/bash
# lane5.sh <run_id> <gpu> <out> <maxlen> <name=state,kv,idx>...: ONE detached job (code/job.sh) running tf5.py processes in parallel (45 s apart); name = <state>_<kv>__<idx>.
RID=$1; G=$2; O=$3; ML=$4; shift 4; C="mkdir -p $O; P=''"
for x in "$@"; do st=${x%%,*}; r=${x#*,}; kv=${r%%,*}; i=${r#*,}; n=${st}_${kv}__$i
  C="$C; python -u \$E96/code/p5/tf5.py --var hf_one --state $st --kv $kv --idx $i --tag _${st}_${kv}__$i --out $O --maxlen $ML > $O/$n.log 2>&1 & P=\"\$P \$!\"; sleep 20"; done
C="$C; rc=0; for q in \$P; do wait \$q || rc=1; done; (exit \$rc)"
bash /SSD/actquant_rloop/work/rloop/experiments/E-0096/code/job.sh "$RID" "$G" "$C"
