#!/bin/bash
# gs14judge.sh GPU NAME ROWS..: judge307.py on one gs14 card (vLLM environment and Llama-3.1-8B in gs14 memory, /dev/shm/aqrl_vllm, aqrl_llama: ours, remove after step 307); rows are sent from E-0194/b, the scores come back
G=$1; N=$2; shift 2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
$S "[ -f /dev/shm/aqrl_llama/DONE ]" || { $S "mkdir -p /dev/shm/aqrl_llama"; (cd $D/../../huggingface/meta-llama/Llama-3.1-8B-Instruct && tar chf - *.json *.safetensors) | ssh -F $F gs02-gs14 "tar xf - -C /dev/shm/aqrl_llama && touch /dev/shm/aqrl_llama/DONE" || exit 1; }
(cd $D && for f in "$@"; do echo E-0194/b/$f; done | tar cf - -T - E-0194/tasks306/lgb/eval.py.txt) | ssh -F $F gs02-gs14 "tar xf - -C $R/assets"
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_judge$N --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v /dev/shm/aqrl_llama:/SSD/huggingface/meta-llama/Llama-3.1-8B-Instruct:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro -v /dev/shm/aqrl_vllm/vllm:$A/venvs/vllm:ro --entrypoint bash $I $A/work/rloop/experiments/E-0194/code/run307j.sh $N $*"; r=$?
$S "cd $R/assets && tar cf - E-0191/logs/judge307_$N.log \$(ls E-0194/b/judge307_$N.json 2>/dev/null)" | tar xf - -C $D; exit $r
