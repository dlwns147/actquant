#!/bin/bash
# run190h.sh (copy of run190d.sh for HG7) ARM_K...: last width diagnostic, 200 non-benchmark prompts per run (W5S W5E DBR RSR EE; K = 0 | 1). cwd E-0190; out/d/ARM_K.jsonl. KV 3 bit, quad codec, as the verdict arms
set -u; cd /SSD/actquant_rloop/E-0190; mkdir -p out/d; C=/SSD/actquant_rloop/work/rloop/experiments/E-0190/code; [ "$E170_DM" = 1 ] || exit 2
export E93_MF=200 E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_190h
for x in "$@"; do A=${x%_*}; P=/SSD/actquant_rloop/E-0190/plans/$A.pt; B=$C/br190.py
  case $A in DBR) P=/SSD/actquant_rloop/E-0189/plans/DB7.pt;; RSR) P=/SSD/actquant_rloop/E-0183/plans/HX1017.pt;; EE) P=/SSD/actquant_rloop/E-0183/plans/HX1017.pt; B=/SSD/actquant_rloop/E-0187/code/br185.py;; HG7) ;; *) exit 2;; esac
  E168_PLAN=$P python -u $B --spec specs/d$x.json --out out/d/$x.jsonl > logs/d_$x.log 2>&1 || { tail -n 15 logs/d_$x.log; exit 1; }; grep -a "done {" logs/d_$x.log | cut -c1-200; echo "$x ok"; done
