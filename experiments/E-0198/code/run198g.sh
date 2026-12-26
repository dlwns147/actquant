#!/bin/bash
# in the container: run198g.sh   end-rule batches of H3 and H4 side by side, then grading
D=$(cd "$(dirname "$0")" && pwd); bash $D/run198p.sh E_H3 E_H4 || exit 1
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh; python3 $D/grade198h.py H3 H4
