#!/bin/bash
# E-0044 rev 6 driver on gs15 (started by the executor with `source scripts/kit.sh; bg E-0044 drive <h> bash <this> [stage]`).
# Stages: smoke -> gate (code/gate.py on the pulled smoke) -> full: 10 gen shards (one GPU each, as gs15 GPUs free up)
# -> select (panel.json) -> 10 panel shards (all arms of an event in one job) -> finalize (aggregate on gs15) -> pull.
# Every run: tools/gs15/run.sh (container from actquant:tf5-gs15, START / EXIT stamps, runs/<run_id>.rc); its launch
# line goes to jobs.jsonl BEFORE the launch, a submitted line after, and its end line when the .rc file appears.
# Polls gs15 every 3 min through ONE ssh master connection (ControlMaster). Stops launching at the first failed run.
# Only GPUs with no process and < 1 GB used are taken (run.sh checks again at launch).
set -u
P=/home1/leesangjun/SJ/actquant/rloop
E=E-0044
X=$P/experiments/$E
JL=$X/jobs.jsonl
C=/NAS/SJ/actquant/rloop/experiments/$E
source $P/tools/gs15/common.sh
STAGE=${1:-smoke}
MAXPAR=${MAXPAR:-8}
CMS=/tmp/aqrl-e44-cm-%C
CM="-o ControlMaster=auto -o ControlPath=$CMS -o ControlPersist=20m"
log() { echo "[drive $(date '+%m-%d %H:%M:%S')] $*"; }
trap '$GS15_SSH $CM -O exit $GS15_HOST 2>/dev/null' EXIT
REV=$(cd $X && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)

declare -A CMD STATE REFUSED        # STATE: wait | run | done | failed
ORDER=()
add() { ORDER+=("$1"); CMD[$1]=$2; STATE[$1]=wait; }

poll() {   # -> FREE (comma list), RC[run_id]="rc s e"
  local out
  out=$($GS15_SSH $CM $GS15_HOST "nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits; echo ---;
    nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader; echo +++;
    for f in $GS15_ROOT/$E/runs/*.rc; do [ -f \"\$f\" ] && echo \"\$(basename \$f .rc) \$(cat \$f)\"; done; true") || return 1
  FREE=$(echo "$out" | sed '/^+++$/,$d' | awk -F', *' '$0=="---"{a=1;next} !a{u[$1]=$2;m[$1]=$3;o[++n]=$1;next} a&&NF>=2{b[$1]++}
    END{s="";for(i=1;i<=n;i++){g=o[i];if(b[u[g]]+0==0&&m[g]+0<1024)s = s (s == "" ? "" : ",") g};print s}')
  unset RC; declare -gA RC
  while read -r rid rc s e; do [ -n "$rid" ] && RC[$rid]="$rc $s $e"; done < <(echo "$out" | sed '1,/^+++$/d')
}

launch() {  # launch <run_id> <gpu>
  local rid=$1 g=$2 out
  python3 -c "import json,sys,datetime; print(json.dumps(dict(run_id=sys.argv[1], exp='E-0044', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), where='ssh:gs15:gpu'+sys.argv[2], host='gs15', gpus=1, gpu_ids=sys.argv[2], gpu_type='RTXPro6000', stack='tf5', image='actquant:tf5-gs15', container='aqrl_E-0044_'+sys.argv[1], log='experiments/E-0044/results/logs/'+sys.argv[1]+'.log', cmd=sys.argv[3], code_rev=sys.argv[4], status='running')))" "$rid" "$g" "${CMD[$rid]}" "$REV" >> $JL
  out=$(bash $P/tools/gs15/run.sh $E $rid $g tf5 "${CMD[$rid]}" 2>&1)
  if echo "$out" | grep -q '^container: '; then
    echo "{\"run_id\": \"$rid\", \"event\": \"submitted\", \"host\": \"gs15\", \"container\": \"aqrl_${E}_$rid\", \"gpu_ids\": \"$g\"}" >> $JL
    STATE[$rid]=run; log "launched $rid on gpu $g"
  else
    echo "{\"run_id\": \"$rid\", \"event\": \"end\", \"status\": \"abandoned\", \"rc\": null, \"end\": $(date +%s), \"by\": \"drive.sh\", \"from\": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1][-300:]))' "$out")}" >> $JL
    REFUSED[$rid]=$(( ${REFUSED[$rid]:-0} + 1 ))
    [ ${REFUSED[$rid]} -ge 3 ] && { STATE[$rid]=failed; log "$rid refused 3 times: failed"; }
    log "launch of $rid refused: $out"; return 1
  fi
}

run_stage() {   # runs every run in ORDER to its end; returns 1 if any failed
  local busy pending g rid
  while :; do
    poll || { log "poll failed; retry in 3 min"; sleep 180; continue; }
    for rid in "${ORDER[@]}"; do
      if [ "${STATE[$rid]}" = run ] && [ -n "${RC[$rid]:-}" ]; then
        read -r rc s e <<< "${RC[$rid]}"
        STATE[$rid]=$([ "$rc" = 0 ] && echo done || echo failed)
        echo "{\"run_id\": \"$rid\", \"status\": \"${STATE[$rid]}\", \"rc\": $rc, \"start\": $s, \"end\": $e, \"host\": \"gs15\"}" >> $JL
        log "$rid ended rc $rc"
        $GS15_SSH $CM $GS15_HOST "docker rm aqrl_${E}_$rid > /dev/null 2>&1" || true
      fi
    done
    busy=0; pending=0
    for rid in "${ORDER[@]}"; do
      [ "${STATE[$rid]}" = run ] && busy=$((busy + 1))
      [ "${STATE[$rid]}" = wait ] && pending=$((pending + 1))
      [ "${STATE[$rid]}" = failed ] && FAILED=1
    done
    if [ "${FAILED:-0}" = 1 ]; then
      [ $busy = 0 ] && { log "a run failed: stop"; return 1; }
    else
      for g in $(echo "$FREE" | tr , ' '); do
        [ $busy -ge $MAXPAR ] && break
        for rid in "${ORDER[@]}"; do
          if [ "${STATE[$rid]}" = wait ]; then launch $rid $g && { busy=$((busy + 1)); pending=$((pending - 1)); }; break; fi
        done
      done
    fi
    [ $busy = 0 ] && [ $pending = 0 ] && return 0
    sleep 180
  done
}

pull() { bash $P/tools/gs15/pull.sh $E; }

if [ "$STAGE" = smoke ]; then
  log "push"; bash $P/tools/gs15/push.sh $E || exit 1
  ORDER=(); add E-0044-smoke5 "bash $C/code/smoke.sh"
  run_stage; rc=$?; pull
  [ $rc = 0 ] || { log "smoke failed"; exit 1; }
  (cd $P && python3 $X/code/gate.py) || { log "gate failed: no full run"; exit 1; }
  log "gate passed"
  STAGE=full
fi
if [ "$STAGE" = full ]; then
  ORDER=()
  for a in 0 1 2 3 4 5 6 7 8 9; do add E-0044-gen-a$a "python3 -u $C/code/gen.py --alloc $a --out $C/results/raw/gen"; done
  run_stage || { pull; exit 1; }
  ORDER=(); add E-0044-select "python3 -u $C/code/select_panel.py --gen $C/results/raw/gen --out $C/results/raw/panel"
  run_stage || { pull; exit 1; }
  ORDER=()
  for a in 0 1 2 3 4 5 6 7 8 9; do
    add E-0044-panel-a$a "python3 -u $C/code/panel.py --alloc $a --gen $C/results/raw/gen --panel $C/results/raw/panel/panel.json --heads $C/results/heads/heads.json --out $C/results/raw/panel"
  done
  run_stage || { pull; exit 1; }
  ORDER=(); add E-0044-finalize "bash $C/code/finalize.sh"
  run_stage; rc=$?; pull
  log "full run finished rc $rc"; exit $rc
fi
