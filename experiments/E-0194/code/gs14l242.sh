#!/bin/bash
# gs14l242.sh GPU RID OUT [STEP] [N]: long242.py on one gs14 card (container aqrl_e187, ours); the 1.36 GB record goes to the container's /dev/shm and is removed at the end (/SSD is full)
set -u; F=/login2-data/leesangjun/.ssh/origin.conf; cd "$(dirname "$0")"; T=/SSD/actquant_rloop/e185/rloop/experiments/E-0194/code; r=recwl_cal.jsonl.rec_$2_R0.pt; d=/dev/shm/aq242_$3
ssh -F $F gs02-gs14 "cat > $T/long242_$3.py" < long242.py || exit 1
ssh -F $F gs02-gs14 "docker exec -i aqrl_e187 bash -c 'mkdir -p $d && cat > $d/r.pt'" < /login2-home/leesangjun/actquant_rloop_parked/E-0190/out/rec190w/$r || exit 1
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'A=/SSD/actquant_rloop; X=\$A/work/rloop/experiments; C=\$X/E-0194/code; cd \$X/E-0098 && source code/env.sh; cd \$A/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$1 N=${5:-1536} PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=\$C:\$X/E-0191/code:\$X/E-0190/code:\$X/E-0187/code:\${PYTHONPATH:-}; python -u \$C/long242_$3.py $d/r.pt $d/o.npz ${4:-1}'"; rc=$?
[ $rc = 0 ] && ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 cat $d/o.npz" > ../long242_$3.npz
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 rm -f $d/r.pt $d/o.npz $d/o.npz.tmp.npz; docker exec aqrl_e187 rmdir $d; rm -f $T/long242_$3.py"; exit $rc
