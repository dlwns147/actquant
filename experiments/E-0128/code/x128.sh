#!/bin/bash
# E-0128 launcher (login node): x128.sh job <run_id> <gpu> <command string>. Refuses if the GPU has >= 1 GB used (checked right before launch). One job per GPU.
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0128
RID=$2; G=$3; shift 3
$SSH "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | awk '{exit !(\$1<1024)}'" || { echo "GPU $G in use"; exit 1; }
CMD="$*"; ENC=$(printf '%s' "$CMD" | base64 -w0)
$SSH "docker exec -d -e CUDA_VISIBLE_DEVICES=$G aqrl_main bash -c 'cd $R && nohup bash code/job128.sh $RID $G \"\$(echo $ENC | base64 -d)\" > $R/logs/wrap_$RID.log 2>&1'"; echo "started $RID on $G"
