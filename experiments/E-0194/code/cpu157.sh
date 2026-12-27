#!/bin/bash
# cpu157.sh: inside ctr147.sh (tf5 image, CPU): ledger, then joint157.py's glue test on c157, then the five old drivers read and compiled as joint157.py --as takes them
A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $A/E-0191
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 E170_DM=1 E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:$PYTHONPATH E168_PLAN=$A/E-0194/U8.pt E191_CMP=U8h E194_PLANB=$A/E-0183/plans/HX1017.pt E194_CMPB=HX1017_u2 E93_MF=9 E194_COPY=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
case " ${*:-ledger dry glue} " in *" ledger "*) python3 $C/mk157.py ledger;; esac
case " ${*:-ledger dry glue} " in *" dry "*) while read d q; do python -u $C/cpu157.py dry $d $q 2>&1 | grep -v "^\[d170\]\|^\[ls126\]" | tail -6 | cut -c1-400; done <<< "- s157
- j157_0
joint144.py s157k
joint148.py s157i
joint152.py s157l
joint138.py s157s
ref144.py s157c";; esac
case " ${*:-ledger dry glue} " in *" glue "*) J157_CRC=1 J115_CHK=1 timeout 1500 python -u $C/joint157.py cpu157 2>&1 | cut -c1-700; echo "glue exit ${PIPESTATUS[0]}";; esac
