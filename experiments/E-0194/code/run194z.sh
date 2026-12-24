#!/bin/bash
# run194z.sh smoke | HF KEY | DF KEY: step 23 (res194b.py) -> E-0191/out/f/f{HF,DF}_KEY.jsonl; smoke = realised loss without the graph, then the same rows with it
set -u; A=/SSD/actquant_rloop; cd $A/E-0191; C=$A/work/rloop/experiments/E-0194/code; [ "$E170_DM" = 1 ] || exit 2; export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_194z
pl() { [ $1 = HF ] && echo $A/E-0183/plans/HX1017.pt || echo $A/E-0189/plans/DB7.pt; }
r() { export E168_PLAN=$(pl $1) E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$2.json'))['rows']))"); python -u $C/res194b.py --spec specs/$2.json --out out/f/$3.jsonl ${4:-} > logs/f_$3.log 2>&1 || { tail -n 15 logs/f_$3.log | cut -c1-500; exit 1; }; grep "res194\]\|done {" logs/f_$3.log | cut -c1-260; }
case $1 in smoke) for a in HF DF; do E194_CHK=1 r $a k23_$a k23_${a}_chk --no-graph; r $a k23_$a k23_${a}_g; done;; *) r $1 f$1_$2 f$1_$2;; esac; echo ok
