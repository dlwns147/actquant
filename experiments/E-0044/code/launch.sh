#!/bin/bash
# E-0044 rev 6 launch (gs15 container, local GPUs, no Slurm): ONE detached job E-0044-full (code/full.sh) on up to 3 GPUs
# that have no process and < 1 GB used at launch (or GPUS=<ids> to name them). Registered scope only: allocations 0-9
# x 100 prompts, panel <= 300 events, arms r0 r1 r2 r3 ta tb. Run from the project root:  bash experiments/E-0044/code/launch.sh
set -eu
P=/SSD/actquant_rloop/work/rloop
X=$P/experiments/E-0044
JL=$X/jobs.jsonl
RID=E-0044-full
LOG=experiments/E-0044/results/logs/$RID.log
cd $P
[ -e $X/results/finalize.done ] && { echo "finalize.done exists: refusing" >&2; exit 2; }
if [ -z "${GPUS:-}" ]; then
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  GPUS=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | \
    awk -F', *' -v busy="$busy" 'BEGIN{n=split(busy,b,"\n");for(i=1;i<=n;i++)B[b[i]]=1} !($2 in B) && $3+0<1024 {print $1}' | head -3 | paste -sd,)
fi
[ -n "$GPUS" ] || { echo "no free GPU" >&2; exit 3; }
NG=$(echo $GPUS | tr , '\n' | wc -l)
# exec_8 (launch_2.md issue 3): the launch tree must be the tree the passing smoke gate ran on (same hash command)
REV=$(cd $X && find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
GATE=$(python3 -c "import json; g=json.load(open('$X/results/smoke/gate.json')); print(g['code_hash'] if g['passed'] and g.get('smoke_code_hash')==g['code_hash'] else 'FAIL')")
[ "$GATE" = "$REV" ] || { echo "code tree $REV is not the smoke-gated tree ($GATE): refusing" >&2; exit 4; }
mkdir -p $X/results/logs
CMD="bash $X/code/full.sh"
python3 -c "import json,sys,datetime; print(json.dumps(dict(run_id=sys.argv[1], exp='E-0044', event='launch', launched=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), where='local:gpu'+sys.argv[2], host=sys.argv[6], gpus=int(sys.argv[3]), gpu_ids=sys.argv[2], gpu_type='RTXPro6000', stack='tf5', log=sys.argv[4], cmd=sys.argv[5], code_rev=sys.argv[7], status='running')))" \
  $RID $GPUS $NG $LOG "$CMD" "$(hostname -s)" $REV >> $JL
CUDA_VISIBLE_DEVICES=$GPUS nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $JL; exit \$rc" > $LOG 2>&1 < /dev/null &
PID=$!
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $PID, \"host\": \"$(hostname -s)\", \"gpu_ids\": \"$GPUS\"}" >> $JL
echo "launched $RID pid $PID gpus $GPUS log $LOG"
