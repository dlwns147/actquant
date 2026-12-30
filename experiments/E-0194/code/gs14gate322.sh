#!/bin/bash
# gs14gate322.sh GPU NAME KEY [N]: gate322in.sh on one gs14 card, model /dev/shm/aqrl_hyb/KEY (gs14vfa320.sh's container)
G=$1; K=$2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_$K --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v /dev/shm/aqrl_hyb:/hyb:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro -v /dev/shm/aqrl_vllm/vllm:$A/venvs/vllm:ro --entrypoint bash $I $A/work/rloop/experiments/E-0194/code/gate322in.sh $K /hyb/$3 ${4:-}"; r=$?
$S "cd $R/assets && tar cf - \$(ls E-0191/logs/$K*.log E-0194/b/$K*.jsonl 2>/dev/null)" | tar xf - -C $D --skip-old-files; echo "part $K rc $r"; exit $r
