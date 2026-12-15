#!/bin/bash
# E-0137 stage-1 finalize (run from rloop root after all 8 jobs ended): pulls pu_*.jsonl, runs analyze137 on gs15 (aqrl_main), writes results/per_unit.jsonl, results/verdict_record.json, results/outputs.jsonl, results/finalize.done.
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; SSHC="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; X=/SSD/actquant_rloop/E-0132; E=/SSD/actquant_rloop/E-0137; set -e
mkdir -p $P/results/raw
FILES(){ for s in s01 s23; do for h in a b; do echo -n "acc137/pu_$1$s$h.jsonl,"; done; done | sed 's/,$//'; }
$SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X && for t in D93 G93; do for s in s01 s23; do for h in a b; do test -s acc137/pu_\$t\$s\$h.jsonl || { echo missing \$t\$s\$h; exit 4; }; done; done; done; python $E/code/analyze137.py --items items/e137_math240.json --d $(FILES D93) --g $(FILES G93) --dargs \"K3 DK93 20004192\" --gargs \"K3 JG20 19998304\" --reservation /SSD/actquant_rloop/E-0128/code125/reservation.json --nseeds 4 --out $E/verdict_record.json --perunit $E/per_unit.jsonl > $E/analyze.out'"
scp -q -o ControlMaster=no -o ControlPath=none -F /login2-data/leesangjun/.ssh/origin.conf "gs02-gs15:$E/verdict_record.json" "gs02-gs15:$E/per_unit.jsonl" "gs02-gs15:$E/jobs137_gs15.jsonl" $P/results/
for t in D93 G93; do for s in s01 s23; do for h in a b; do scp -q -o ControlMaster=no -o ControlPath=none -F /login2-data/leesangjun/.ssh/origin.conf "gs02-gs15:$X/acc137/pu_$t$s$h.jsonl" $P/results/raw/; done; done; done
$SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; python $E/code/outputs137.py $E/outputs.jsonl acc137 \$(for t in D93 G93; do for s in s01 s23; do for h in a b; do echo -n \"\$t\$s\$h \"; done; done; done)'"
scp -q -o ControlMaster=no -o ControlPath=none -F /login2-data/leesangjun/.ssh/origin.conf "gs02-gs15:$E/outputs.jsonl" $P/results/outputs.jsonl
echo "full pm files (gen_ids, text): gs15 $X/acc137/*_pm.jsonl" > $P/results/outputs_pointer.txt
echo "E-0137-w* via jobs137_gs15.jsonl; tags: D93/G93 x s01/s23 x a/b" > $P/results/finalize.done
