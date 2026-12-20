#!/bin/bash
# chain176.sh (p2, LOCK176 v2): 1 parity gate (GPU 3) -> 2 eight-row preflight (GPU 3) -> 3 timing/cost + KV-width gate -> 4 main queue on GPUs 3,5,6 -> 5 score + analyse. Detached; log logs/chain176.log. STOP file ends it (checked between steps and by the workers).
P=/SSD/actquant_rloop/E-0176; cd $P; J=$P/jobs_remote.jsonl; log() { echo "$(date -Is) $*" | tee -a logs/chain176.log; }
touch $J; X=/SSD/actquant_rloop/E-0168
waitgpu() { n=0; while [ $n -lt 3 ]; do [ -e $P/STOP ] && exit 0; u=$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); if [ "$u" -lt 100 ]; then n=$((n+1)); else n=0; fi; sleep 20; done; }
# 1 parity gate
waitgpu 3; sleep $((RANDOM % 40)); [ "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 100 ] || { log "GPU 3 taken at parity start -> chain exits (restart it)"; exit 8; }
s=$(date +%s); echo "{\"run_id\": \"E-0176-p2-parity\", \"event\": \"started\", \"t\": $s, \"gpu\": 3}" >> $J
( source $X/code/env168e.sh; export TRITON_CACHE_DIR=$P/triton_parity PYTHONPATH=$P/code:$PYTHONPATH CUDA_VISIBLE_DEVICES=3 E169_KVW=16 E126_BP=0 E169_CHUNK=128 E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max E93_MF=64; mkdir -p results; python -u code/parity176.py $P/plans/F32.pt $P/results/parity176.json > logs/parity176.log 2>&1 ); rc=$?
echo "{\"run_id\": \"E-0176-p2-parity\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s), \"gpu\": 3}" >> $J; rm -rf $P/triton_parity
[ $rc = 0 ] || { log "parity script failed rc=$rc"; exit 6; }
python3 -c "import json,sys; d=json.load(open('$P/results/parity176.json')); sys.exit(0 if d['gate_pass'] else 1)" || { log "PARITY GATE FAILED: $(cat results/parity176.json | tr -d '\n ')"; exit 6; }
log "parity gate passed"
# 2 preflight (queue worker on GPU 3 exits when queue_pf.txt is empty)
[ -e $P/STOP ] && exit 0
bash code/queue176.sh 3 $P/queue_pf.txt > logs/worker_pf_g3.log 2>&1 < /dev/null
n=$(cat out_pf/pf_a?_*.jsonl 2>/dev/null | grep -c '"hit_cap"'); log "preflight rows $n / 8"
[ "$n" = 8 ] || { log "preflight incomplete -> stop"; exit 4; }
# 3 gate: KV widths per arm, tok/s, projected cost (hard bound 71 M tokens as in report.md)
python3 - <<'PY' > logs/pf_gate.txt 2>&1 || { log "pf gate failed: $(cat logs/pf_gate.txt)"; exit 5; }
import json,glob,sys
tot=0; n=0; bad=[]
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0176/out_pf/timing_pf_*.jsonl')):
    d=json.loads(open(f).readline()); a=d['arm']; print(a,d['kv'],d['state'][:12],'tok',d['tok'],'wall',round(d['wall']),'tok/s',round(d['tok_per_s'],1),'kvw',d.get('kvw'),'kvq_calls',d.get('kvq_calls'),'per_row_MiB',round(d['per_row_mib']),'peak',round(d['peak_gib'],1))
    want = 16 if a.startswith(('pf_a3','pf_a4')) else 3
    if d.get('kvw')!=want: bad.append(a+' kvw')
    if want==16 and d.get('kvq_calls')!=0: bad.append(a+' kvq')
    tot+=d['tok']; n+=1
print('arms',n,'bad',bad)
sys.exit(1 if bad or n<8 else 0)
PY
cat logs/pf_gate.txt >> logs/chain176.log
# 4 main queue: workers on GPUs 3,5,6 (each waits for its GPU)
for g in 3 5 6; do setsid bash code/queue176.sh $g $P/queue_main.txt > logs/worker_main_g$g.log 2>&1 < /dev/null & done
wait
n=$(grep -c '"end"' $J); log "main workers exited; end events $n"
[ -e $P/STOP ] && exit 0
source $X/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0128/code125:$PYTHONPATH
python3 code/score176.py out results/scored176.jsonl >> logs/chain176.log 2>&1 && python3 code/analyze176.py results/scored176.jsonl results/p1_analysis >> logs/chain176.log 2>&1
log "chain done"
