#!/bin/bash
# exec_2 fix round: relaunch E-0054-niah-pace-4b (rc 1: CUDA OOM in pace_ppl.py lm_head chunk, GPU 3 shared with the
# four 4B GSM8K cells, ~79 GB used) as E-0054-niah-pace-4b-r2 on the free GPU 1. Same registered command; only the GPU
# changes, plus PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (allocator setting, no numeric effect).
# run_niah.py resumes from results/niah/4b.jsonl (100/100 rows done -> skips), then PACE 32K PPL {none, pace48}.
cd /SSD/actquant_rloop/work/rloop
source experiments/E-0054/code/env.sh
RID=E-0054-niah-pace-4b-r2; G=1; E=$E54; H=$(hostname -s); LOG=$E/results/logs/$RID.log
CMD='export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; python $HQ/scripts/run_niah.py --config $E54/code/configs/niah_4b.yaml && python $E54/code/pace_ppl.py --model $M4B --out $E54/results/pace/4b.jsonl'
REV=$(cd $E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
python -c 'import json,sys,datetime; print(json.dumps({"run_id": sys.argv[1], "exp": "E-0054", "event": "launch", "launched": datetime.datetime.now().isoformat(timespec="seconds"), "where": "local:gpu" + sys.argv[2], "host": sys.argv[3], "gpus": 1, "gpu_ids": sys.argv[2], "gpu_type": "RTXPRO6000", "log": "experiments/E-0054/results/logs/" + sys.argv[1] + ".log", "cmd": sys.argv[4], "code_rev": sys.argv[5], "status": "running", "supersedes": "E-0054-niah-pace-4b"}))' "$RID" "$G" "$H" "$CMD" "$REV" >> $E/jobs.jsonl
CUDA_VISIBLE_DEVICES=$G nohup bash -c "s=\$(date +%s); echo \"START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES\"; $CMD; rc=\$?; e=\$(date +%s); echo \"EXIT \$rc \$e\"; echo \"{\\\"run_id\\\": \\\"$RID\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> $E/jobs.jsonl; exit \$rc" > $LOG 2>&1 &
echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"pid\": $!, \"host\": \"$H\"}" >> $E/jobs.jsonl
echo "launched $RID pid $! code_rev $REV"
