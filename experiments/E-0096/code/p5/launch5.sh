#!/bin/bash
# p5 round 1: W4 awqclipstd, KV fp, state codec in {fp32, pace, gga, gpw, rtn8} x 4 fp traces, 5 parallel workers on GPU 4.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0096 || exit 1
Q=""; for st in fp pace gga gpw rtn8; do for i in 91 309 407 427; do Q="$Q $st,fp,$i"; done; done
bash code/p5/lane5q.sh E-0096-p5-r1b 4 /SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p5/full 5 $Q
