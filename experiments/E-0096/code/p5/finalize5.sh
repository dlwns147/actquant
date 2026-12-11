#!/bin/bash
# p5 finalize: table from results/p5/full (+ p3 kv4 runs) -> results/p5/p5_table.md. Run after E-0096-p5-r1b ends (and after the kv4 round, E-0096-p5-r2, if launched).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1; source code/env.sh
python code/p5/analyze5.py results/p5/full results/p3/full results/p5/p5_table.md > results/p5/analyze5.log 2>&1 && echo ok > results/p5/finalize.done
