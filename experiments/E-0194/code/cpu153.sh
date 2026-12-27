#!/bin/bash
# cpu153.sh: inside ctr147.sh (tf5 image, CPU): kernel split test, then joint153.py glue test on the short specs s153c (KAr) and s153cd (KD)
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0194/code:$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E93_MF=6 E194_COPY=0 E168_PLAN=$A/E-0194/U8.pt OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u $X/E-0194/code/cpu153.py split 2>&1 | tail -8 | cut -c1-300
E191_CMP=U8a E194_PLANB=$A/E-0194/A2.pt E194_CMPB=A2 CPS153=s153c timeout 450 python -u $X/E-0194/code/joint153.py cpu153 2>&1 | tail -25 | cut -c1-600
E191_CMP=U8h E194_PLANB=$A/E-0189/plans/DB7.pt E194_CMPB=DB7_u2 CPS153=s153cd timeout 450 python -u $X/E-0194/code/joint153.py cpu153 2>&1 | tail -25 | cut -c1-600
