#!/bin/bash
# ar_lane.sh <gpu> <arm>: wait (up to 3 h) for the end line of E-0076-quant-<arm> in jobs.jsonl, then nothink.sh on that GPU.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
for i in $(seq 720); do
  l=$(grep "\"E-0076-quant-$2\"" jobs.jsonl | grep '"event": "end"' | tail -n 1)
  case $l in *'"status": "done"'*) exec bash code/nothink.sh $1 $2;; *'"status": "failed"'*) echo "quant failed"; exit 1;; esac
  sleep 15
done; exit 1
