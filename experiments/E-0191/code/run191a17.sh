#!/bin/bash
# run191a17.sh I: step 17 (promotions / demotions only). Dump W5S's state at 6,144 again (sd_I), then go on with WP and WD (sp_I)
set -u; cd /SSD/actquant_rloop/E-0191; C=/SSD/actquant_rloop/work/rloop/experiments; O=$C/E-0191/calls; mkdir -p $O/st_out; [ "$E170_DM" = 1 ] || exit 2
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191a E191_ST=/tmp/st PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}; mkdir -p $E191_ST
go() { L=$O/joblogs/$3.log; E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$2.json'))['rows']))") E168_PLAN=$1 python -u $C/E-0191/code/brst191.py --spec specs/$2.json --out $O/st_out/$3.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "brst191\|br190\] rsr:" $L | cut -c1-400; echo "$3 ok"; }
E191_DUMP=$E191_ST/W5S.pt go /SSD/actquant_rloop/E-0190/plans/W5S.pt sd_$1 sd17_$1_W5S
for p in WP WD; do go /SSD/actquant_rloop/E-0191/plans/$p.pt sp_$1 sp_$1_$p; done
