#!/bin/bash
cd /SSD/actquant_rloop/E-0128/p5; source /SSD/actquant_rloop/E-0128/code125/env128a.sh
A=""; for f in plans/m*_s*.json; do b=$(basename $f .json); A="$A $b=$f"; done
P5_FORCE_PLAN=1 python3 code/mkrun_p5.py /SSD/actquant_rloop/E-0128/calib118.pt plans $A
