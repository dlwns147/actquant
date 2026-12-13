#!/bin/bash
# E-0119 chain (inside aqrl_main): wait for the 4 A0 generation shards to end -> sel119 (eligibility count + 32 pilot prefixes) -> run119 pilot,
# 6 shards on GPUs 0 1 2 4 5 7 (job119.sh checks each GPU is free) -> when all 6 end, ana119.
X=/SSD/actquant_rloop/E-0119; cd $X
until [ "$(grep -c '"run_id": "E-0119-gen-s[0-3]", "event": "end"' jobs.jsonl)" -ge 4 ]; do sleep 30; done
source code/env119.sh; cd $X
python code/sel119.py gen sel119.json 512 32 > logs/sel119.log 2>&1 || exit 1
sleep 20
i=0; for g in 0 1 2 4 5 7; do bash code/job119.sh E-0119-pilot-s$i $g "python -u code/run119.py --sel sel119.json --out pilot --shard $i/6"; i=$((i+1)); done
until [ "$(grep -c '"run_id": "E-0119-pilot-s[0-5]", "event": "end"' jobs.jsonl)" -ge 6 ]; do sleep 20; done
python code/ana119.py pilot sel119.json /SSD/actquant_rloop/E-0111/code/reservation.json pilot119.json > logs/ana119.log 2>&1
echo CHAIN_DONE >> logs/ana119.log
