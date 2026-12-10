#!/bin/bash
# E-0096 full run: two detached lanes (GPU 5: kv2p then fp; GPU 7: kv4 then kv3), each arm = 200 E-0090 items, cap 32,768, resumable by item id (re-run = continue).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1
grep -q '"run_id": "E-0096-L5"' jobs.jsonl && { echo already launched; exit 1; }
O=/SSD/actquant_rloop/E-0096/raw; mkdir -p $O
run() { echo "timeout 21600 python -u \$E96/code/run96.py --arm $1 --out $O --sel all --mem_gib 88 || rc=1"; }
bash code/job.sh E-0096-L5 5 "rc=0; $(run kv2p); $(run fp); (exit \$rc)"
bash code/job.sh E-0096-L7 7 "rc=0; $(run kv4); $(run kv3); (exit \$rc)"
