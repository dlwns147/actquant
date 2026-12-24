#!/bin/bash
# run194c68.sh cN | cL | cM: step 68 bit checks on 8 rows, 400 tokens. cN = cmp191.py alone on spec KN (must equal mix68's KN_c); cL = lin191.py alone (E191_RSR=1: law in exact layers, uncompensated codec for the first write) on spec KA; cM = mix68.py with ZERO compensation on the same spec (must equal cL)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; cd $A/E-0191 || exit 2; [ "${E170_DM:-}" = 1 ] || exit 2; j=$1
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$C/E-0194/code:$C/E-0191/code:$C/E-0190/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_194t68_${CUDA_VISIBLE_DEVICES:-0} E168_PLAN=$A/E-0194/F1.pt E191_CMP=F1u E191_LIN=FU E93_MF=8
python3 -c "
import numpy as np,os;f='out/coef/F1Z_cmp.npz';z=np.zeros((24,32),np.float32);np.savez(f,ah=z,bh=z,ch=z,kap=.5,tau=.05,plan='F1')"
case $j in cN) P=$C/E-0191/code/cmp191.py;; cL) P=$C/E-0191/code/lin191.py; export E191_RSR=1;; cM) P=$C/E-0194/code/mix68.py; export E191_CMP=F1Z;; *) exit 3;; esac
python -u $P --spec specs/t68_$j.json --out out/f/t68_$j.jsonl > logs/f_t68_$j.log 2>&1 && echo "$j ok" || { tail -n 15 logs/f_t68_$j.log | cut -c1-500; echo "$j FAIL"; exit 1; }
