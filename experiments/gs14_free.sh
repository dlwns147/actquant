#!/bin/bash
# gs14_free.sh: free gs14 GPUs (< 500 MiB used), one index per line; run BEFORE every Slurm submission (user 12-21, 12-24: gs14 first). The plain name `gs14` does not resolve; this route does.
timeout 30 ssh -n -o BatchMode=yes -o ConnectTimeout=10 -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<500{print $1}'; [ ${PIPESTATUS[0]} = 0 ] || echo "gs14 NOT CHECKED: ssh failed" >&2
