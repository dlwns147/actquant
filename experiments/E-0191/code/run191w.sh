#!/bin/bash
# speed build of the linear law: kernel check (two head layouts), then the 6-row smoke of r68 again with the one-pass kernel
set -u; C=/SSD/actquant_rloop/work/rloop/experiments; cd /SSD/actquant_rloop/E-0191; export TRITON_CACHE_DIR=/tmp/triton_191w PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-} E191_LIN=W5S E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E93_MF=64
HKT=32 python -u -c "import sys; sys.argv=['x','--spec','specs/fslinq.json','--out','/tmp/x']; import br190; sys.argv=['x','gtest']; exec(open('$C/E-0191/code/linq191.py').read())" 2>&1 | grep -v Warn | tail -5 | cut -c1-600
bash $C/E-0191/code/run191v.sh fslinq:W5S:HX1017
