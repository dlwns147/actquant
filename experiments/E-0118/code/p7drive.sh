#!/bin/bash
# E-0118 p7 driver (kit bg helper; one line per poll). Steps, each gated on the previous:
#  1. wait for the smoke jobs E-0118-p7-smkA / smkB (end lines in jobs.jsonl, written by vllm_job.sbatch);
#  2. known-answer checks (cmp118p7: PK = PKref at 128K / 1536 MB, ALL32f = PK at 64K / 768 MB token-identical; eviction counters = ledger;
#     compaction / slot / ring / over-cap checks) -> results/p7/smoke_cmp.{txt,json}; any failure -> results/p7/STOP.md, exit 3;
#  3. score the A0 screen, pick the added tasks by the written rule (select118p7) -> results/p7/task_choice.{md,json};
#  4. feasibility on the final task set (feas118p7) -> results/p7/feas118p7.{md,json};
#  5. submit the production jobs of p7jobs.py on B200-ZT (<= 3 p7 jobs queued / running, <= 4 aqrl_ jobs in the pool), jobs.jsonl lines
#     before / after each sbatch; a failed job is resubmitted once (the runner skips rows already written);
#  6. when all ended: score, ana118p7, cmp118p7 -> results/p7/, results/probes/p7_tables.md; copy rows + logs; remove kernel-plan copies.
# usage: bash code/p7drive.sh   (from the project root)
set -u
P=/login2-data/leesangjun/SJ/actquant/rloop; X=$P/experiments/E-0118; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0118
J=$X/jobs.jsonl; R=$X/results/p7; C=$X/code; SL=/data-store1/leesangjun/SSD/SJ/actquant_rloop/slurm_logs
cd $P; mkdir -p $R
log() { echo "[p7drive] $(date '+%m-%d %H:%M:%S') $*"; }
endline() { grep "\"run_id\": \"$1\", \"event\": \"end\"" $J | tail -1; }
REV=$(cd $X && find code -type f -name '*.py' | sort | xargs sha256sum | sha256sum | cut -c1-12)
submit() {  # rid time cmd
  local rid=$1 t=$2 cmd=$3 c64 jid
  c64=$(echo -n "$cmd" | base64 -w0)
  python3 -c "import json,sys,datetime; print(json.dumps(dict(run_id=sys.argv[1], exp='E-0118', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), where='slurm:B200-ZT', gpus=1, gpu_ids='slurm', gpu_type='B200', log=sys.argv[4], cmd=sys.argv[2], code_rev=sys.argv[3], status='running')))" "$rid" "$cmd" "$REV" "$SL/aqrl_E0118_${rid#E-0118-}_<jobid>.out" >> $J
  jid=$(sbatch --parsable -J aqrl_E0118_${rid#E-0118-} -p B200-ZT -q zt -t $t --export=ALL,E=E-0118,RID=$rid,ENVF=env118v.sh,CMD64=$c64 $P/tools/slurm/vllm_job.sbatch)
  echo "{\"run_id\": \"$rid\", \"event\": \"submitted\", \"job_id\": \"$jid\", \"host\": \"$(hostname -s)\"}" >> $J
  log "submitted $rid -> $jid"
}

# 1
while true; do
  a=$(endline E-0118-p7-smkA); b=$(endline E-0118-p7-smkB)
  [ -n "$a" ] && [ -n "$b" ] && break
  log "smoke: A ${a:+ended} B ${b:+ended}; queue: $(squeue -h -u leesangjun -o '%j:%T:%M' | grep p7 | tr '\n' ' ')"
  sleep 120
done
log "smoke ended: $a | $b"
# 2
python3 $C/cmp118p7.py $D/p7smoke $R/smoke_cmp.json PK_m1536.jsonl PKref_m1536.jsonl ALL32f_m768L64.jsonl PK_m768L64.jsonl > $R/smoke_cmp.txt 2>&1; rc=$?
cat $R/smoke_cmp.txt
for f in $D/p7smoke/timing_*.jsonl $D/p7screen/timing_*.jsonl; do python3 -c "import json,sys; [print('[timing]', sys.argv[1].split('/')[-1], {k: (round(v) if isinstance(v, float) else v) for k, v in json.loads(l).items() if k in ('n','finished','sec','in_tokens','prefill_tok_s','gpu_peak_extra','gpu','MML')}) for l in open(sys.argv[1])]" $f; done
if [ $rc != 0 ] || [ "$(echo "$a $b" | grep -o '"status": "done"' | wc -l)" != 2 ]; then
  { echo "# p7 STOPPED at the smoke ($(date -Is))"; echo; echo "cmp rc $rc; end lines:"; echo "$a"; echo "$b"; echo '```'; cat $R/smoke_cmp.txt; echo '```'; } > $R/STOP.md
  log "smoke failed -> $R/STOP.md"; exit 3
fi
# 3
python3 $C/score118p7.py $D/p7screen $R/screen_per_unit.jsonl $D/items/p7/c60 || exit 4
ns=$(wc -l < $R/screen_per_unit.jsonl)
if [ "$ns" != 50 ]; then { echo "# p7 STOPPED: A0 screen has $ns rows, expected 50 ($(date -Is))"; } > $R/STOP.md; log "screen incomplete -> STOP.md"; exit 4; fi
python3 $C/select118p7.py $R/screen_per_unit.jsonl $R/task_choice.json > $R/task_choice.md || exit 4
ADD=$(tail -1 $R/task_choice.md); TASKS="ru_mk3,ru_vt,ru_cwe,ru_qa2,$ADD"; cat $R/task_choice.md; log "tasks $TASKS"
# 4
(cd $C && python3 feas118p7.py reservation.json $D/items/p7 $R/feas118p7.json 256,320,384,448,512,768 512,640,768,832,1024,1536 $TASKS > $R/feas118p7.md) || exit 5
# 5
python3 $C/p7jobs.py $TASKS > $R/jobs.txt; NJ=$(wc -l < $R/jobs.txt); log "$NJ production jobs"
declare -A TRIES
while true; do
  nend=0; nq=$(squeue -h -u leesangjun -o '%j' | grep -c '^aqrl_E0118_p7-')
  npool=$(squeue -h -p B200-ZT -o '%j' | grep -c '^aqrl_')
  while IFS=$'\t' read -r rid t cmd; do
    e=$(endline $rid)
    if [ -n "$e" ] && echo "$e" | grep -q '"status": "done"'; then nend=$((nend + 1)); continue; fi
    if squeue -h -u leesangjun -n aqrl_E0118_${rid#E-0118-} -o '%i' | grep -q .; then continue; fi
    if grep -q "\"run_id\": \"$rid\", \"event\": \"submitted\"" $J && [ -z "$e" ]; then continue; fi   # submitted, end line not yet written
    n=${TRIES[$rid]:-0}
    if [ -n "$e" ] && [ "$n" -ge 2 ]; then nend=$((nend + 1)); continue; fi                 # failed twice: give up on it
    if [ $nq -lt 3 ] && [ $npool -lt 4 ]; then submit "$rid" "$t" "$cmd"; TRIES[$rid]=$((n + 1)); nq=$((nq + 1)); npool=$((npool + 1)); fi
  done < $R/jobs.txt
  log "production: ended $nend/$NJ; p7 queued/running $nq; aqrl_ in B200-ZT $npool; rows $(cat $D/p7/*.jsonl 2>/dev/null | grep -vc '"sec"')"
  [ $nend -ge $NJ ] && break
  sleep 120
done
# 6
python3 $C/score118p7.py $D/p7 $R/per_unit.jsonl $D/items/p7 && python3 $C/ana118p7.py $R/per_unit.jsonl $D/p7 $R/ana118p7.json > $R/ana118p7.md
python3 $C/cmp118p7.py $D/p7 $R/cmp118p7.json > $R/cmp118p7.txt 2>&1
mkdir -p $R/rows $R/smoke_rows $R/screen_rows $R/logs
rsync -a --exclude 'e67_*' $D/p7/ $R/rows/; rsync -a --exclude 'e67_*' $D/p7smoke/ $R/smoke_rows/; rsync -a $D/p7screen/ $R/screen_rows/
cp $SL/aqrl_E0118_p7-* $R/logs/ 2>/dev/null
{ echo "# E-0118 p7 tables ($(date -u +%FT%TZ))"; echo; echo "tasks: $TASKS"; echo; cat $R/ana118p7.md; echo; echo '### known-answer counters (cmp118p7.py, production)'; echo '```'; cat $R/cmp118p7.txt; echo '```'; } > $X/results/probes/p7_tables.md
rm -rf $D/p7/e67_* $D/p7smoke/e67_*
log "done: tables -> results/probes/p7_tables.md; rows copied to results/p7/rows; kernel-plan copies removed"
