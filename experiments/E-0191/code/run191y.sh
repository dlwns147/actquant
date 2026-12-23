#!/bin/bash
# queue check of the slow law: graph off + explicit shadow matrices, spec fslinq (6 rows, W5S law); text must equal fslin (graph on)
set -u; C=/SSD/actquant_rloop/work/rloop/experiments; cd /SSD/actquant_rloop/E-0191; export E191_RSR=0 E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191y PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E191_LIN=W5S E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E93_MF=6; [ "$E170_DM" = 1 ] || exit 2
python -u $C/E-0191/code/lin191s.py --spec specs/fslin.json --out out/f/fslin_shadow.jsonl --no-graph > logs/f_fslin_shadow.log 2>&1 || { tail -n 20 logs/f_fslin_shadow.log | cut -c1-600; exit 1; }; grep shadow logs/f_fslin_shadow.log | tail -n 8
