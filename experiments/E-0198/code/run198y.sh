#!/bin/bash
# in the container: run198y.sh   end-rule text of the continuations, then grading of HL and HC
D=$(cd "$(dirname "$0")" && pwd); bash $D/run198h.sh E_X || exit 1
cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh; python3 $D/grade198x.py
