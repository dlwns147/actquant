#!/bin/bash
# cpu152.sh: CPU test of joint152.py in the gs14 container
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=6 E194_COPY=0
timeout 520 python -u $X/E-0194/code/joint152.py cpu152 2>&1 | tail -30 | cut -c1-500
