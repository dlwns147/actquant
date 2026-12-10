#!/bin/bash
# smoke2.sh: re-smoke after the dtype-log change in gsm95.py (q35_2b think cap 256 on the 2 smoke items) + engine95 vs HF greedy check (both dense models).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
rc=0
bash code/runm.sh q35_2b awqonly results/smoke/raw/q35_2b/cap256b think:sample:256 --smoke --bs 2 || rc=1
for K in q3_4b q3_17b; do ( source code/env.sh; export MK=$K MPATH=${MP[$K]}; python code/check95d.py ) || rc=1; done
exit $rc
