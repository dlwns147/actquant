#!/bin/bash
# E-0175 p1 one-GPU job: qualification (stages/qual.sh) and the two forced replays (HX1017 plan) concurrently on the same GPU.
X=/SSD/actquant_rloop/E-0175; cd $X; mkdir -p out results/p1
export PLANF=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
python -u $X/code/dith175.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt $X/results/p1/ref_zebra.json 512 > $X/out/replay_zebra.log 2>&1 &
P1=$!
python -u $X/code/dith175.py /SSD/actquant_rloop/E-0169/p1/cap_c24.pt $X/results/p1/ref_dsr.json 512 > $X/out/replay_dsr.log 2>&1 &
P2=$!
bash $X/code/stages/qual.sh > $X/out/qual.out 2>&1
wait $P1 $P2; echo P1ALL-DONE
