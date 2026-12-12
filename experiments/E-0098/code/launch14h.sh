#!/bin/bash
# exec_14 E-0100 re-measure on engine98j (KV group 128): ONE job per (arm, item set), cap 32,768, largest B (packed98i's formula), MF 128,
# output /SSD/actquant_rloop/E-0100/raw98j/<ARM>_<SET>.jsonl (+ timing_<ARM>_<SET>.jsonl). Rows resume by item id.
#   bash code/launch14.sh gs15 <ARM> <SET> <GPU>     gs15 aqrl_main (job14e.sh; GPU must have no process and < 1 GiB)
#   bash code/launch14.sh slurm <ARM> <SET>          Slurm RTXPro6000 (E-0100 slurm100.sbatch; output on /data-store1/.../E-0100/raw98j)
# ARM: R K K2 S5 Sb K3S5 K2S5 K3Sb K2Sb;  SET: e90 (E-0090 items) | new200 (E-0097 new200) | short200 (E-0100 short200.json)
# Launch lines go to the CLUSTER E-0100/jobs.jsonl (both venues); gs15 jobs also write launch / pid / end lines to the gs15 copy.
set -eu
where=$1; arm=$2; set_=$3; gpu=${4:-}
X=/SSD/actquant_rloop/work/rloop/experiments; E100=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0100; E98=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098
case $set_ in e90) it="";; new200) it="--items $X/E-0097/results/items/new200.json";; short200) it="--items /SSD/actquant_rloop/E-0100/short200.json";; *) echo "set?"; exit 1;; esac
case $arm in R|K|K2|S5|Sb|K3S5|K2S5|K3Sb|K2Sb) ;; *) echo "arm?"; exit 1;; esac
RID=E-0100-${JV:-j2}-$arm-$set_; J=$E100/jobs.jsonl
grep -q "\"run_id\": \"$RID\", \"exp\"" $J && { echo "$RID already launched"; exit 1; }
REV=$(cd $E98 && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
if [ $where = gs15 ]; then
  CMD="E98I_ANYCAP=1 E98_KVG=128 E93_MF=128 python -u \$E98C/run100j.py --row $arm --name ${arm}_$set_ --out /SSD/actquant_rloop/E-0100/raw98j --sel all --cap ${CAP:-16384} $it"
  LOG=gs15:$X/E-0100/results/logs/$RID.log; WHERE=gs15:aqrl_main; HOST=gs15
else
  CMD="E98I_ANYCAP=1 E98_KVG=128 E93_MF=128 python -u $X/E-0098/code/run100j.py --row $arm --name ${arm}_$set_ --out /SSD/actquant_rloop/E-0100/raw98j --sel all --cap ${CAP:-16384} $it"
  LOG=$E100/results/logs/$RID.log; WHERE=slurm; HOST=$(hostname -s); gpu=slurm
  [ ! -e $LOG ] || { echo "$LOG exists"; exit 1; }
fi
python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0100",event="launch",launched=a[2],where=a[3],host=a[4],gpus=1,gpu_ids=a[5],gpu_type=__import__("os").environ.get("GTYPE","RTXPro6000"),log=a[6],cmd=a[7],code_rev="e98j:"+a[8],status="running",note="exec_14 engine98j KV g128 re-measure (D-084)")))' \
  "$RID" "$(date -Is)" "$WHERE" "$HOST" "$gpu" "$LOG" "$CMD" "$REV" >> $J
if [ $where = gs15 ]; then
  out=$(ssh -F /login2-data/leesangjun/.ssh/origin.conf ${SSHOPT:-} gs02-gs15 "docker exec aqrl_main bash /SSD/actquant_rloop/work/e98j_code/code/job14e.sh $RID $gpu '$CMD'") || true
  echo "$out"
  pid=$(echo "$out" | awk -v r=$RID '$1==r {print $2}')
  if [ -n "$pid" ]; then echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $pid, \"host\": \"gs15\"}" >> $J
  else echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"failed\", \"rc\": 1, \"note\": \"not started: $out\"}" >> $J; exit 1; fi
else
  unset TMPDIR
  ID=$(RID=$RID CMD64=$(printf '%s' "$CMD" | base64 -w0) sbatch --parsable --export=ALL -p ${HP_PART:-H200} -q ${HP_QOS:-add_hpgpu} -J aqrl_$RID -o $LOG $E100/code/slurm100.sbatch)
  echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"job_id\": \"$ID\", \"host\": \"$(hostname -s)\"}" >> $J
  echo "$RID $ID $(squeue -h -j $ID -o %T,%r)"
fi
