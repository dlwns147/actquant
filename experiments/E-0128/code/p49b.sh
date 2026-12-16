#!/bin/bash
# E-0128 p49 orchestrator (gs15 aqrl_main, cwd E-0128, launch once with nohup). 0) p48 end: ana_p48 -> p48/ana.md; 1) wait for all stride-1 unit cells; 2) tables + joint DP (S72/S82/S93) + plans; 3) GPU 7 whole-plan cells (s128 + s1 quarters),
# accuracy P49S72 (GPU 0), P49S82 (1), P49S93 (2), P49S82s10 (5, only if S82 != AQJ82s); 4) ana_p49 -> p49/ana.md.
X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; cd $X || exit 1; JL=$X/jobs_gs15.jsonl; mkdir -p p49/done logs
log() { echo "[$(date +%H:%M:%S)] $*"; }
# 0
while ps aux | grep -v grep | grep -q "p48run.sh\|p12acc.sh [0-9] P48"; do sleep 60; done
[ -e p48/ana.md ] && [ -s p48/ana.md ] || { ( source code/env128g.sh; python3 code/ana_p48.py /SSD/actquant_rloop/E-0132/acc12 > p48/ana.md 2> logs/E-0128-p48-ana.err ); log "ana_p48 rc $?"; }
# (p48 end line is written by the PI call after filling results/probes/p48.md)
# 1
python3 - <<'P'
import os, time, glob
cells = [l.strip() for f in glob.glob('p49/*.txt') if os.path.basename(f).startswith(('st_', 'list')) for l in open(f) if l.strip()]
t0 = time.time()
while time.time() - t0 < 12 * 3600:
    miss = [c for c in cells if not all(os.path.exists(f'p49/cells_q{q}/PLAN_{c}_m1000_s1.json') for q in range(4))]
    if not miss: break
    time.sleep(60)
else: raise SystemExit(f'timeout, missing {len(miss)}')
print(len(cells), 'cells complete')
P
[ $? = 0 ] || { log "tables incomplete"; exit 1; }
log "tables complete"
# holders: p50run.sh treats "p49u.sh <gpu> " in a command line as a p49 chain -> keep GPUs reserved during the CPU gap (killed when the real jobs run)
declare -A HP; for g in 0 1 2 5 7; do bash -c 'sleep 21600' "p49u.sh $g hold" & HP[$g]=$!; done
trap 'kill ${HP[@]} 2>/dev/null' EXIT
# 2
( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; python3 code/mkcost49.py > p49/mkcost.log 2>&1 ) || { log "mkcost49 failed"; exit 1; }
( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; rm -rf p49/mk; cp -r p47/mk p49/mk; cp code/mkp49.py p49/mk/code/
  ( cd p49/mk && python3 code/mkp49.py $X/p49/costs_p49.npz $X/p49/costs9_p49.npz $X/p49/plans_j ) > p49/mkp49.log 2>&1 || exit 1
  mkdir -p p49/conv; for t in 72 82 93; do cp p49/plans_j/bits_S$t.npy p49/conv/; done
  python3 p12/conv_p12.py p49/conv && python3 code/p49plans.py ) > p49/mkplan.log 2>&1 || { log "plan build failed"; exit 1; }
log "plans built"
# 3
CELLS=$(python3 -c "import json;print(','.join(f'PLAN=p49/addr={t}:1000' for t in json.load(open('p49/addr/runs.json'))))")
whole() { source code/env128g.sh; export CUDA_VISIBLE_DEVICES=7 TRITON_CACHE_DIR=/tmp/triton49w
  while :; do U=$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] && break; sleep 60; done
  python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2.pt --model $W16 --strides 128 --keep --out p49/cells_whole --cells "$CELLS" > logs/E-0128-p49-whole128.log 2>&1
  for q in 0 1 2 3; do python -u code/strided128_p44.py --traces p47/traces_wt2.json --items p47/items_wt2.json --teacher-file p47/teacher_wt2_s1.pt --model $W16 --strides 1 --sub p47/sub_q$q.json --keep --out p49/cells_whole_q$q --cells "$CELLS" > logs/E-0128-p49-whole1_q$q.log 2>&1; done; kill ${HP[7]} 2>/dev/null; }
acc() { G=$1; TAG=$2; echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"launch\", \"status\": \"running\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G (code/p39run.sh via p49b.sh)\", \"eta\": \"$(date -d '+90 min' +%Y-%m-%dT%H:%M)\", \"note\": \"$TAG, 480 rows\"}" >> $JL
  bash code/p39run.sh $G $TAG; true; echo "{\"run_id\": \"E-0128-$TAG\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"where\": \"gs15 GPU $G\"}" >> $JL; }
whole & acc 0 P49S72 & acc 1 P49S82 & acc 2 P49S93 &
grep -q "^P49S82s10|" p12/accjobs.txt && acc 5 P49S82s10 &
sleep 30; kill ${HP[0]} ${HP[1]} ${HP[2]} 2>/dev/null; grep -q "^P49S82s10|" p12/accjobs.txt || kill ${HP[5]} 2>/dev/null
wait; log "all jobs done"
# 4
( source code/env128g.sh; python3 code/ana_p49.py /SSD/actquant_rloop/E-0132/acc12 > p49/ana.md 2> logs/E-0128-p49-ana.err ); log "ana_p49 rc $?"
echo "{\"run_id\": \"E-0128-p49\", \"exp\": \"E-0128\", \"event\": \"end\", \"status\": \"done\", \"t\": $(date +%s), \"note\": \"stride-1 unit tables + S72/S82/S93 + accuracy; p49/ana.md\"}" >> $JL
