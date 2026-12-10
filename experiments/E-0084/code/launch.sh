#!/bin/bash
# E-0084 full run: exactly the registered arms a2k3 and a2mix on E-0068's 300 GSM8K test items (nothink greedy + sampled 1K,
# think sampled 16K; same bs, seeds, items as E-0068), as 2 detached jobs (code/job.sh stamps, own end line) on GPUs 4 (a2k3) and 5 (a2mix)
# (PI-assigned), one lane per arm in parallel (peak 39.5 GiB each in E-0068's think run -> cap 46 GiB each, one per GPU).
# References a2 (KV4) and a3 (KV2) are E-0068's audited outputs and are not re-run. No after_pid chaining (pids are never reaped).
set -u
cd /SSD/actquant_rloop/work/rloop/experiments/E-0084
mkdir -p results/raw/gsm
for ag in a2k3:4 a2mix:5; do
  a=${ag%:*}; g=${ag#*:}
  bash code/job.sh E-0084-full-$a $g 46 0 "bash code/lane.sh results/raw/gsm full $a"
done
echo "launched 2 jobs; see jobs.jsonl"
