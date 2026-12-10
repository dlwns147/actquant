#!/bin/bash
# launch.sh: the registered full run as two detached lanes (each waits for ONE empty GPU via job95.sh; at most 2 GPUs in all):
#   E-0095-full-A: q35_4b (awqonly, awqclipstd), then q3_17b      E-0095-full-B: q35_2b, then q3_4b
# Needs results/n_per_model.json (written after the pilot; {"q35_4b": 300, ...}) and the builds. Refuses to start twice.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
[ -f results/n_per_model.json ] || { echo "no results/n_per_model.json" >&2; exit 2; }
[ -f results/sanity.json ] || { echo "no sanity" >&2; exit 2; }
grep -q '"E-0095-full-A"' jobs.jsonl && { echo "already launched" >&2; exit 4; }
setsid nohup bash code/job95.sh E-0095-full-A 1 "bash code/full.sh q35_4b q3_17b" > results/logs/lane_full_A.out 2>&1 &
sleep 1
setsid nohup bash code/job95.sh E-0095-full-B 1 "bash code/full.sh q35_2b q3_4b" > results/logs/lane_full_B.out 2>&1 &
sleep 2; echo launched
