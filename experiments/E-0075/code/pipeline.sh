#!/bin/bash
# E-0075 full pipeline on one GPU: item 1 (score_sim on split A, W 1024) -> item 2 (alloc, <= 30 exchanges) ->
# item 3 (replay on split B, all configs + fp, W 1024) -> analyze (finalize.sh). Exits on the first failing step.
set -e
source /SSD/actquant_rloop/work/rloop/experiments/E-0075/code/env.sh
cd $E75/code
R=$E75/results
AIDS=$(python3 -c "import common as C; print(','.join(map(str, C.split()[0])))")
python3 score_sim.py --model $M4B --ids $AIDS --W 1024 --out $R/score > $R/logs/score.log 2>&1
python3 alloc.py --score_dir $R/score --out $R --kmax 30 --W 1024 > $R/logs/alloc.log 2>&1
CIDS=$(python3 -c "import json; print(','.join(str(c['cid']) for c in json.load(open('$R/replay_plan.json'))['configs']))")
python3 replay.py --model $M4B --plan $R/replay_plan.json --cids $CIDS --W 1024 --bs 250 --out $R/replay --tag all > $R/logs/replay.log 2>&1
bash $E75/code/finalize.sh
