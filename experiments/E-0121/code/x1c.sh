#!/bin/bash
# E-0121 p1c launcher: x1c.sh start <worker> <gpu>  (push code first with x121g.sh push)
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0121
$SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $3 | awk '{exit !(\$1<1024)}'" || { echo "GPU $3 in use"; exit 1; }
$SSH "docker exec -d -e CUDA_VISIBLE_DEVICES=$3 aqrl_main bash -c 'cd $R && nohup bash code/wk1c.sh $2 $3 > $R/logs_c$2.log 2>&1'"; echo started $2 on $3
