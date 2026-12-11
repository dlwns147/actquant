#!/bin/bash
# gpu_queue.sh — E-0051 smoke queue driver (started with kit.sh `bg`, time-limited). All gs15 GPUs were busy at exec_3
# (E-0050): every 5 minutes it asks free_gpus.sh (one ssh call); on the first free GPU it appends the launch line to
# jobs.jsonl, starts E-0051-smoke with tools/gs15/run.sh (one GPU, tf5), appends the submitted line, then every 5 minutes
# checks runs/E-0051-smoke.rc (one ssh call); when it exists it pulls the results (pull.sh) and appends the end line.
# It launches nothing else (the full run waits for the next executor call to check the smoke).
set -u
P=/login2-data/leesangjun/SJ/actquant/rloop
cd $P || exit 1
source tools/gs15/common.sh
E=E-0051; RID=E-0051-smoke; J=$P/experiments/$E/jobs.jsonl
X=/NAS/SJ/actquant/rloop/experiments/$E
CMD="mkdir -p $X/results/smoke/raw && python3 -u $X/code/unit51.py --device cuda --out $X/results/smoke/unit51_cuda.json && \
python3 -u $X/code/run51.py --model llama --cfgs b3_g32_t1,b2_g128_t1 --inputs $X/results/inputs --out $X/results/smoke/raw/E-0051-smoke-llama \
 --n_gov 1 --n_wiki 2 --n_json 2 --n_niah 1 --jb_gov 1 --jb_wiki 2 && \
python3 -u $X/code/run51.py --model qwen3 --cfgs s0le6 --inputs $X/results/inputs --out $X/results/smoke/raw/E-0051-smoke-qwen3 \
 --n_gov 1 --n_wiki 2 --n_json 2 --n_niah 1 --jb_gov 1 --jb_wiki 2 && \
python3 -u $X/code/finalize.py --raw $X/results/smoke/raw --out $X/results/smoke"
REV=$(cd experiments/$E && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
echo "$(date -Iseconds) queue start, code_rev $REV"
while :; do
  g=$(bash tools/gs15/free_gpus.sh 2>/dev/null | cut -d, -f1)
  if [ -n "$g" ]; then
    echo "{\"run_id\": \"$RID\", \"exp\": \"$E\", \"event\": \"launch\", \"launched\": \"$(date -Iseconds)\", \"where\": \"ssh:gs15\", \"container\": \"aqrl_${E}_$RID\", \"gpus\": 1, \"gpu_ids\": \"$g\", \"gpu_type\": \"$GS15_GPU_TYPE\", \"log\": \"experiments/$E/results/logs/$RID.log\", \"cmd\": \"unit51 cuda && run51 llama b3_g32_t1,b2_g128_t1 + qwen3 s0le6 (n_gov 1, n_wiki 2, n_json 2, n_niah 1) && finalize -> results/smoke\", \"code_rev\": \"$REV\", \"status\": \"running\", \"by\": \"code/gpu_queue.sh\"}" >> $J
    if bash tools/gs15/run.sh $E $RID $g tf5 "$CMD"; then
      echo "{\"run_id\": \"$RID\", \"event\": \"submitted\", \"container\": \"aqrl_${E}_$RID\", \"pid\": null, \"host\": \"gs15\"}" >> $J
      echo "$(date -Iseconds) launched on gpu $g"; break
    fi
    echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"failed\", \"rc\": -1, \"note\": \"launch refused (gpu $g taken meanwhile); queue retries\", \"host\": \"gs15\"}" >> $J
    gs15 "docker rm aqrl_${E}_$RID" > /dev/null 2>&1
  fi
  sleep 300
done
while :; do
  sleep 300
  rc=$(gs15 "cat $GS15_ROOT/$E/runs/$RID.rc 2>/dev/null")
  [ -n "$rc" ] || continue
  set -- $rc
  bash tools/gs15/pull.sh $E
  echo "{\"run_id\": \"$RID\", \"status\": \"$([ "$1" = 0 ] && echo done || echo failed)\", \"rc\": $1, \"start\": $2, \"end\": $3, \"from\": \"gs15 runs/$RID.rc (gpu_queue.sh)\", \"host\": \"gs15\"}" >> $J
  echo "$(date -Iseconds) smoke ended rc $1; pulled"; break
done
