#!/bin/bash
# gs14vllm408.sh GPU TAG NAME.. (step 408) = gs14vllmb.sh for ref408.py: throw-away container of our own (aqrl_vllm408_TAG), outputs come back to E-0194/b
G=$1; T=$2; shift 2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_vllm408_$T --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v $R/hf:/SSD/huggingface:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro -v /dev/shm/aqrl_vllm/vllm:$A/venvs/vllm:ro --entrypoint bash $I $A/work/rloop/experiments/E-0194/code/run408.sh $T $*"; r=$?
$S "cd $R/assets && tar cf - E-0191/logs/ref408_$T.log \$(for n in $*; do ls E-0194/b/ref408_\$n.jsonl 2>/dev/null; done)" | tar xf - -C $D; echo "part $T rc $r"; exit $r
