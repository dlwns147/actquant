#!/bin/bash
# gs14an354.sh GPU NAME (host; step 354 second part): hy354r.py on Qwen2.5-7B-Instruct in a throw-away container that sees gs14's /SSD/huggingface (aqrl_e187 has another folder at that path; r4447 failed on that)
G=$1; K=$2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_an354 --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp -e USER=lab -e USE_HUB_KERNELS=0 -e PYTHONDONTWRITEBYTECODE=1 --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v /SSD/huggingface:/hfm:ro -v $R/qwen/Qwen3.5-4B:/q35:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro --entrypoint bash $I -c 'python3 -u $A/work/rloop/experiments/E-0194/code/hy354r.py /hfm/Qwen/Qwen2.5-7B-Instruct qwen25_7b > $A/E-0191/logs/$K.log 2>&1'; tail -n 75 $R/assets/E-0191/logs/$K.log | cut -c1-300 | grep -v 'it/s'"
$S "grep -q 'hy354. DONE' $R/assets/E-0191/logs/$K.log"
