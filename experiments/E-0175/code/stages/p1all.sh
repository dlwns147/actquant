#!/bin/bash
# E-0175 p1 one-GPU job: qualification (stages/qual.sh) and the two forced replays (HX1017 plan) concurrently on the same GPU.
X=/SSD/actquant_rloop/E-0175; cd $X; mkdir -p out results/p1
export PLANF=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt
python -u code/dith175.py /SSD/actquant_rloop/E-0159/cap/cap_a.pt results/p1/ref_zebra.json 512 > out/replay_zebra.log 2>&1 &
P1=$!
python -u code/dith175.py /SSD/actquant_rloop/E-0169/p1/cap_c24.pt results/p1/ref_dsr.json 512 > out/replay_dsr.log 2>&1 &
P2=$!
bash code/stages/qual.sh > out/qual.out 2>&1
wait $P1 $P2; echo P1ALL-DONE
