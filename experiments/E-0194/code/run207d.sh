#!/bin/bash
# run207d.sh NAME: where test207's mixed (bits, K) check leaves the reference (diagnosis, test207d.py)
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; export E190_LAM=32 E190_EPS=0.2 E194_COPY=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E191_CMP=U8a E168_PLAN=$A/E-0194/U8.pt E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 E93_MF=8 TRITON_CACHE_DIR=/tmp/triton_all
python -u $C/test207d.py unit mix 2>&1 | grep -v "^\[d170\]\|^\[ls126\]\|Warning" | tee $A/E-0191/logs/$1.log | cut -c1-600
