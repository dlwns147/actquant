#!/bin/bash
# fit236.sh synth|pack : pack on the host, fit on gs14's CPU (8 processes, 1 thread each), bring back fit236.{txt,npz}
cd "$(dirname "$0")"; F=/login2-data/leesangjun/.ssh/origin.conf; T=/SSD/actquant_rloop/e185/rloop/experiments/E-0194/code
python3 fit236.py $1 || exit 1; for f in fit236.py pack236.npz; do ssh -F $F gs02-gs14 "cat > $T/$f" < $f; done
rm -f ../fit236_$1.log; bash gs14cpu.sh ../fit236_$1.log 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; python $C/fit236.py fit $C/fit236_out'
[ $1 = pack ] && for e in txt npz; do ssh -n -F $F gs02-gs14 "cat $T/fit236_out.$e" > ../fit236.$e; done; exit 0
