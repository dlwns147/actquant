#!/bin/bash
# fit240.sh NAME [n|v]: pack on the host, fit on gs14's CPU (8 processes), bring back NAME.{txt,npz}. NAME = fit240a (no build-up files yet) or fit240 (with them); one choice by left-out texts over all forms
cd "$(dirname "$0")"; F=/login2-data/leesangjun/.ssh/origin.conf; T=/SSD/actquant_rloop/e185/rloop/experiments/E-0194/code
python3 fit240.py pack || exit 1; ssh -F $F gs02-gs14 "cat > $T/fit240_$1.py" < fit240.py; ssh -F $F gs02-gs14 "cat > $T/pack240.npz" < pack240.npz
rm -f ../$1.log; bash gs14cpu.sh ../$1.log "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FORMS=$2; python \$C/fit240_$1.py fit \$C/$1"
for e in txt npz; do ssh -n -F $F gs02-gs14 "cat $T/$1.$e" > ../$1.$e; done; exit 0
