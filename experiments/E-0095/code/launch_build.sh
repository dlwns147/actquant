#!/bin/bash
# launch_build.sh: two build lanes (1 GPU each, each waits for an empty GPU): hybrids (q35_4b, q35_2b) and dense (q3_4b, q3_17b).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
setsid nohup bash code/job95.sh E-0095-build-hyb 1 "bash code/build.sh q35_4b && bash code/build.sh q35_2b" > results/logs/lane_build_hyb.out 2>&1 &
setsid nohup bash code/job95.sh E-0095-build-dense2 1 "bash code/build.sh q3_4b && bash code/build.sh q3_17b" > results/logs/lane_build_dense.out 2>&1 &
sleep 2; echo launched
