#!/bin/bash
# launch154.sh <gpu> <stream k> <shard i> <nshards> <skip names or ''> : detached vLLM capture job for one shard of the 21 plans on stream k (container aqrl_main, gs15)
R=/SSD/actquant_rloop; G=$1; K=$2; I=$3; N=$4; SKIP=$5; RID=E-0154-cap-s$K-sh$I-g$G
CELLS=$(ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec aqrl_main python3 $R/E-0154/code/mkcells.py $I $N '$SKIP'")
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -d aqrl_main bash -c 'bash $R/E-0154/code/run154.sh $G $R/E-0154/out/main_s$K $R/E-0154/logs/$RID.log --stream $R/E-0154/streams/stream$K.pt --gloc $R/E-0154/out/g/gloc_s$K.pt --gfull $R/E-0154/out/g/gfull_s$K.pt --cells $CELLS > $R/E-0154/logs/$RID.log 2>&1'"
echo "{\"run_id\": \"$RID\", \"where\": \"gs15:aqrl_main\", \"gpus\": 1, \"gpu_ids\": \"$G\", \"gpu_type\": \"RTX PRO 6000 Blackwell\", \"log\": \"$R/E-0154/logs/$RID.log\", \"cmd\": \"code/run154.sh $G out/main_s$K h154.py stream$K shard $I/$N\", \"code_rev\": \"uncommitted h154 v1\", \"status\": \"running\", \"host\": \"gs02-gs15\", \"eta\": \"$6\"}" >> /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0154/jobs.jsonl
