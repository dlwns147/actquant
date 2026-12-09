#!/bin/bash
# requires E-0063-full-a and E-0063-full-b ended done in jobs.jsonl
cd /SSD/actquant_rloop/work/rloop/experiments/E-0063
for r in E-0063-full-a E-0063-full-b; do grep -q "\"run_id\": \"$r\", \"status\": \"done\"" jobs.jsonl || { echo "$r not done"; exit 1; }; done
python code/finalize.py results/full E-0063-full-a E-0063-full-b && cp results/full/per_unit.jsonl results/full/outputs.jsonl results/full/metrics.json results/ && cp results/full/finalize.done results/
