#!/bin/bash
# t367.sh TAG (step 367; container, one card, through gs14c.sh GPU t367.sh t367): THE PARITY TEST: test367c.py gpu (engine codes against hybridquant fake_quant), then grid367.py's self-tests. Expected last line: t367 PASS
C=$(cd "$(dirname "$0")" && pwd); A=/SSD/actquant_rloop; exec > >(tee $A/E-0191/logs/$1.log) 2>&1; export TMPDIR=/dev/shm/aqrl_tmp TRITON_CACHE_DIR=/dev/shm/aqrl_tmp/triton_$1 PYTHONDONTWRITEBYTECODE=1; mkdir -p $TMPDIR; r=0
python3 -u $C/test367c.py gpu || r=1
bash $C/run367.sh 0 --selftest-only || r=1
rm -rf /dev/shm/aqrl_tmp/triton_$1; [ $r = 0 ] && echo "t367 PASS" || echo "t367 FAIL"; sleep 1; exit $r
