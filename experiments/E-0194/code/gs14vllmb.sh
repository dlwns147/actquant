#!/bin/bash
# gs14vllm.sh GPU K: part K (of 8) of the step 306 gate with vLLM on one gs14 card: throw-away container of our own, environment from /dev/shm/aqrl_vllm; output comes back to E-0194/b
G=$1; K=$2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_vllmb$K --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v $R/hf:/SSD/huggingface:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro -v /dev/shm/aqrl_vllm/vllm:$A/venvs/vllm:ro --entrypoint bash $I $A/work/rloop/experiments/E-0194/code/run306b.sh $K"; r=$?
$S "cd $R/assets && tar cf - E-0191/logs/ref306b_U$K.log \$(ls E-0194/b/ref306b_U$K.jsonl 2>/dev/null)" | tar xf - -C $D; echo "part $K rc $r"; exit $r
