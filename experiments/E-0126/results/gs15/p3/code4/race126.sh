#!/bin/bash
# E-0126 p3 race (login node, nohup): every stage of code/stages126p3.txt is already a Slurm RTXPro6000 job (sjob126.sh, ids in jobs.jsonl
# "submitted" lines). Stages are walked in order; for each one:
#   - its Slurm twin left PENDING (running / ended / cancelled)  -> nothing on gs15 (skip line not written; Slurm owns it)
#   - gs15 GPU 7 free (< 1 GiB, no compute process) while the twin is still PENDING -> scancel the twin, run the stage on GPU 7 (x126.sh run),
#     wait for its end line in the gs15 jobs.jsonl.
# Stages that need s1's json: on gs15 only once the json is there (copied from /data-store1 if s1 ran on Slurm); after a gs15 s1 the json is
# copied to /data-store1 so the Slurm twins (they poll for it 20 min) can read it. Poll 120 s. Timeout 16 h. End: x126.sh pull, end line.
# usage: bash race126.sh <stages file> | --test-twin <rid> | --test-gpu
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; J=$X/jobs.jsonl; GPU=7
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -n -o ConnectTimeout=20 gs02-gs15"; GJ=/SSD/actquant_rloop/E-0126/jobs.jsonl
DS=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126/p3; GS=/SSD/actquant_rloop/E-0126/p3; JS=bench126s_rtx.json
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
gfree() { local m n; m=$($SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU" 2>/dev/null | tr -d ' ')
  n=$($SSH "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c \$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU)" 2>/dev/null)
  [ -n "$m" ] && [ "$m" -lt 1024 ] && [ "${n:-1}" = 0 ]; }
twin() { grep -h "\"run_id\": \"$1\", \"event\": \"submitted\"" $J | tail -1 | sed -n 's/.*"job_id": "\([0-9]*\)".*/\1/p'; }
tstate() { local s; s=$(squeue -h -j "$1" -o %T 2>/dev/null); echo "${s:-GONE}"; }
endst() { grep -h "\"run_id\": \"$2\", \"event\": \"end\"" $1 2>/dev/null | tail -1 | sed -n 's/.*"status": "\([a-z]*\)".*/\1/p'; }
if [ "$1" = --test-twin ]; then i=$(twin $2); echo "job=[$i] state=[$(tstate $i)]"; exit 0; fi
if [ "$1" = --test-gpu ]; then gfree && echo "GPU $GPU free" || echo "GPU $GPU busy"; exit 0; fi
TMPJ=$X/results/.gj126p3.jsonl; t0=$(date +%s); S1GS=0
tout() { [ $(( $(date +%s) - t0 )) -gt 57600 ] && { echo "{\"run_id\": \"E-0126-p3-race\", \"event\": \"end\", \"status\": \"timeout\", \"at\": \"$1\"}" >> $J; exit 1; }; }
while IFS='|' read -r rid need cmd; do
  [ -z "$rid" ] && continue
  id=$(twin $rid)
  while :; do
    st=$(tstate $id); [ "$st" != PENDING ] && { echo "$(date -Is) $rid: Slurm $id $st -> Slurm"; break; }
    if [ "$need" != "-" ]; then          # needs s1's json on gs15
      $SSH "test -s $GS/$JS" || { [ -s $DS/$JS ] && rsync -a -e "$RS" $DS/$JS gs02-gs15:$GS/ ; }
      $SSH "test -s $GS/$JS" || { sleep 120; tout $rid; continue; }
    fi
    if gfree && [ "$(tstate $id)" = PENDING ]; then
      scancel $id; echo "{\"run_id\": \"$rid\", \"event\": \"end\", \"status\": \"cancelled\", \"slurm\": \"$id\", \"note\": \"race126: gs15 GPU 7 free first; runs there\"}" >> $J
      bash $X/code/x126.sh run "$rid" $GPU "$cmd" < /dev/null
      while :; do sleep 120; $SSH "cat $GJ" > $TMPJ 2>/dev/null; [ -n "$(endst $TMPJ $rid)" ] && break; tout $rid; done
      [ "$rid" = E-0126-p3-s1 ] && $SSH "test -s $GS/$JS" && rsync -a -e "$RS" gs02-gs15:$GS/$JS $DS/
      break
    fi
    sleep 120; tout $rid
  done
done < "$1"
bash $X/code/x126.sh pull < /dev/null; rm -f $TMPJ
echo "{\"run_id\": \"E-0126-p3-race\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"gs15 results pulled to results/gs15\"}" >> $J
