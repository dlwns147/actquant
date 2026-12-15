#!/bin/bash
# E-0137 smoke (run from rloop root, login node -> gs15): 2 items x 1 seed per arm, cap 1024, GPUs 0 (D) and 1 (G). Then analysis checks run by code/smoke_check.sh.
SSHC="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
$SSHC 'cd /SSD/actquant_rloop/E-0132; for g in "0 D93sm" "1 G93sm"; do set -- $g; (docker exec -e JOBS=/SSD/actquant_rloop/E-0137/accjobs_smoke.txt -e OUTD=acc137smoke -e CAPV=1024 aqrl_main bash -c "s=\$(date +%s); echo START \$s; bash /SSD/actquant_rloop/E-0137/code/e137acc.sh $1 $2; rc=\$?; echo EXIT \$rc \$(date +%s)" > /SSD/actquant_rloop/E-0137/smoke_$2.out 2>&1 &) ; done; sleep 2; echo launched'
