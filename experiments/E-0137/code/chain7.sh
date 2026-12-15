#!/bin/bash
# exec_5 GPU-7 chain (gs15 aqrl_main; started detached by smoke.sh gpu): (1) four reference runs (ref137_run.sh: unmodified p12acc.sh via the exported-function hook, and the E-0137 worker, both through idwrap131.py),
# (2) packed-arena measurements K3D93 and K3G93 with the live PW queue check (arena137.py), (3) the 2-item x 1-seed production smoke rows D93sm / G93sm at cap 1024 through e137acc.sh.
E=/SSD/actquant_rloop/E-0137; X=/SSD/actquant_rloop/E-0132; export CUDA_VISIBLE_DEVICES=7
bash $E/code/ref137_run.sh 7 REF137D5:old REF137G5:old D93ref5:new G93ref5:new; echo "ref137 rc $?"
for r in K3D93 K3G93; do ( source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh; export E126C=/SSD/actquant_rloop/E-0126/code E126_PLANDIR=/SSD/actquant_rloop/E-0126/plans TRITON_CACHE_DIR=/tmp/triton137a PYTHONPATH=/SSD/actquant_rloop/E-0126/code:$PYTHONPATH; cd $E/arena; timeout 400 python -u $E/code/arena137.py $r $r.json > $r.log 2>&1 ); echo "arena $r rc $?"; done
JOBS=$E/accjobs_smoke.txt OUTD=acc137smoke CAPV=1024 bash $E/code/e137acc.sh 7 D93sm G93sm; echo "smoke rows rc $?"
rm -rf /tmp/triton137a
