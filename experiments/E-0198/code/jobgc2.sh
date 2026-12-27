#!/bin/bash
# jobgc2.sh X cK : N16 seed 2: grade2 by mk140c2.py, then the 24,576-token scorer
P=/login2-data/leesangjun/SJ/actquant/rloop; source $P/experiments/E-0098/code/env_cluster.sh; A=/SSD/actquant_rloop; m=$(echo $1 | tr HR hr)
kjob -J aqrl_e198_gr$1 -p ${PARTS:-L40S,RTX6000ADA,RTXPro6000} -q ${QOS:-normal} ${GRES---gres=gpu:1} --cpus-per-task=4 --mem=40G --time=0:15:00 --exclude=n83,n87,n90,n94,n95,n96 --image $IMAGE=$IMAGE_TAR \
 --mount $ASSETS:$A --mount $HFC:/SSD/huggingface:ro --mount $PROJ:$A/work/rloop --mount $TF5_HOST:$A/work/search_tf5 \
 -- bash -c "cd $A/work/rloop/experiments/E-0098 && source code/env.sh && export PYTHONDONTWRITEBYTECODE=1 && cd $A/E-0191 && python3 $A/work/rloop/experiments/E-0198/code/mk140c2.py grade2 $2 && python3 $A/work/rloop/experiments/E-0194/code/score24.py d40${2}2"
