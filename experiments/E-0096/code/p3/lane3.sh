#!/bin/bash
# lane3.sh <run_id> <gpu> <out> <maxlen> <var[:idx]>...: ONE detached job (code/job.sh: jobs.jsonl lines, START / EXIT stamps) on one assigned GPU
# that runs the given tf3.py variants as parallel processes (launches 45 s apart: weight-load peaks do not overlap); var:idx = that variant on
# one trace (file <var>__<idx>.pt). Per-process logs <out>/<name>.log; rc = 0 only if every process ends rc 0. maxlen 0 = whole trace.
RID=$1; G=$2; O=$3; ML=$4; shift 4; C="mkdir -p $O; P=''"
for x in "$@"; do v=${x%%:*}; i=${x#*:}; if [ "$i" = "$x" ]; then a=""; n=$v; else a="--idx $i --tag __$i"; n=${v}__$i; fi
  C="$C; python -u \$E96/code/p3/tf3.py --var $v $a --out $O --maxlen $ML > $O/$n.log 2>&1 & P=\"\$P \$!\"; sleep 45"; done
C="$C; rc=0; for q in \$P; do wait \$q || rc=1; done; (exit \$rc)"
bash /SSD/actquant_rloop/work/rloop/experiments/E-0096/code/p3/../job.sh "$RID" "$G" "$C"
