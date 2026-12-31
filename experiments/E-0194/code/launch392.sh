#!/bin/bash
# launch392.sh (login node, from rloop/): step 393's three runs and step 392's two gates on gs14's free cards; stops at the first refusal and prints it whole
C=experiments/E-0194/code
r(){ python3 scripts/lab.py run E-0194 --gpus 1 --on gs14 --hours "$1" --note "$2" -- "${@:3}" > /login-scratch/claude-9112/s/745504671245/scratchpad/l.txt 2>&1; grep -o "E-0194-r[0-9]* started" /login-scratch/claude-9112/s/745504671245/scratchpad/l.txt || { grep -iE "refused|quota|left|error" /login-scratch/claude-9112/s/745504671245/scratchpad/l.txt | head -5; exit 1; }; }
r 0.5 "step 393: control, all KV units at once in our driver, counters" bash $PWD/$C/gs14d.sh '{gpu}' k371c.sh q179kr1Od
r 0.7 "step 393: the same at 8K, seed 0" bash $PWD/$C/gs14d.sh '{gpu}' k371c.sh q179u50Od0
r 0.7 "step 393: the same at 8K, seed 1" bash $PWD/$C/gs14d.sh '{gpu}' k371c.sh q179u50Od1
r 0.4 "step 392: uncompressed gate, counters K 3 6 12, Nemotron-3-Nano-4B" bash $PWD/$C/gs14gate322.sh '{gpu}' gate392_nemo4b nemo4b
r 0.4 "step 392: uncompressed gate, counters K 3 6 12, Falcon-H1R-7B" bash $PWD/$C/gs14gate322.sh '{gpu}' gate392_h1r7 h1r7
