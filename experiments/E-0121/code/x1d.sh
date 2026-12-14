#!/bin/bash
# E-0121 p1d launcher (login node): x1d.sh job <run_id> <gpu> <acc1d.sh arg> | x1d.sh wk <worker> <gpu>. Refuses if the GPU has >= 1 GB used.
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0121
case $1 in job) G=$3;; wk) G=$3;; *) exit 2;; esac
$SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | awk '{exit !(\$1<1024)}'" || { echo "GPU $G in use"; exit 1; }
case $1 in
  job) $SSH "docker exec -d -e CUDA_VISIBLE_DEVICES=$G aqrl_main bash -c 'cd $R && nohup bash code/job1d.sh $2 $G bash code/acc1d.sh $4 > $R/logs_$2.log 2>&1'"; echo "started $2 on $G";;
  wk)  $SSH "docker exec -d -e CUDA_VISIBLE_DEVICES=$G aqrl_main bash -c 'cd $R && nohup bash code/wk1d.sh $2 $G > $R/logs_dd$2.log 2>&1'"; echo "started wk $2 on $G";;
esac
