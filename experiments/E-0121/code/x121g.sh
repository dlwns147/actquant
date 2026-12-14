#!/bin/bash
# E-0121 gs15 launcher: push | start <worker> <gpu> [pre] | status
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"; R=/SSD/actquant_rloop/E-0121
case $1 in
  push) $SSH "mkdir -p $R/items $R/plans"; rsync -a --exclude __pycache__ -e "$RS" $X/code/ gs02-gs15:$R/code/; rsync -a -e "$RS" $X/items/ gs02-gs15:$R/items/; rsync -a -e "$RS" $X/results/plans/ gs02-gs15:$R/plans/;;
  start) $SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $3 | awk '{exit !(\$1<1024)}'" || { echo "GPU $3 in use"; exit 1; }
         $SSH "docker exec -d -e CUDA_VISIBLE_DEVICES=$3 aqrl_main bash -c 'cd $R && nohup bash code/wk121.sh $2 $3 $4 > $R/logs_wk$2.log 2>&1'";;
  status) $SSH "tail -n 2 $R/logs_wk*.log; ls $R/grid/m*/pu_*.jsonl 2>/dev/null | wc -l; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '";;
esac
