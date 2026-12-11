#!/bin/bash
# E-0045 exec_8 helper (started via scripts/kit.sh bg, hard time limit): wait for one free gs15 GPU (free_gpus.sh every
# 5 min, one ssh call each), then push code/ + search_tf5 and launch E-0045-cd-gs15-tf5 (chunk_diag.py, new stack, both
# models, 16K) with tools/gs15/run.sh; appends the launch / submitted lines to jobs.jsonl and exits.
set -u
P=/login2-data/leesangjun/SJ/actquant/rloop; E=E-0045; RID=E-0045-cd-gs15-tf5; J=$P/experiments/$E/jobs.jsonl
EC=/NAS/SJ/actquant/rloop/experiments/$E
CMD="rc=0; for m in llama qwen3; do LC_HF=/SSD/actquant_rloop/models python3 -u $EC/code/chunk_diag.py --model \$m --out $EC/results/chunkdiag/gs15_tf5 --inputs $EC/results/longctx/inputs || rc=1; done; (exit \$rc)"
cd $P || exit 1
while true; do
  F=$(bash tools/gs15/free_gpus.sh 2>/dev/null)
  if [ -n "$F" ]; then
    g=${F%%,*}; echo "$(date +%F_%T) free: $F -> gpu $g"
    bash tools/gs15/push.sh $E || exit 1
    REV=$(cd experiments/$E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
    printf '{"run_id": "%s", "exp": "%s", "event": "launch", "launched": "%s", "where": "ssh:gs15:gpu%s", "container": "aqrl_%s_%s", "gpus": 1, "gpu_ids": "%s", "gpu_type": "RTXPro6000", "stack": "tf5", "image": "actquant:tf5-gs15", "attn": "sdpa + Blackwell policy", "log": "experiments/%s/results/logs/%s.log", "cmd": %s, "status": "running", "code_rev": "%s", "by": "helper E-0045/gs15cd (exec_8)"}\n' \
      "$RID" "$E" "$(date -Iseconds)" "$g" "$E" "$RID" "$g" "$E" "$RID" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$CMD")" "$REV" >> $J
    bash tools/gs15/run.sh $E $RID $g tf5 "$CMD"; rc=$?
    printf '{"run_id": "%s", "event": "submitted", "container": "aqrl_%s_%s", "where": "ssh:gs15:gpu%s", "run_sh_rc": %s}\n' "$RID" "$E" "$RID" "$g" "$rc" >> $J
    exit $rc
  fi
  echo "$(date +%F_%T) no free gs15 GPU"; sleep 300
done
