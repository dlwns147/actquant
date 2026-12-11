#!/bin/bash
# E-0022: CPU-only placeholder job so the engine tracks the step-0 Slurm job 1714738 (its `rloop job` wrapper died in
# the engine restart, so the engine no longer waits on it). Ends when step 0 has written results/panels.json or its
# log shows the end marker __RLOOP_T1. Does no computation.
H=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results
L=$H/jobs/20261204-032646_c47342_step0.log
while [ ! -f $H/panels.json ] && ! grep -q "__RLOOP_T1" $L; do sleep 60; done
sleep 30
ls -la $H/panels.json 2>&1; tail -3 $L
