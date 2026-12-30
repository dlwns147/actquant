#!/bin/bash
# gs14q9_setup.sh: the 9B on gs14 without writing a model to its /SSD: the 9B's tree (q9root), a copy of the code and /tmp live in the host's memory (/dev/shm/aqrl_q9); the original 9B is there already. Container aqrl_q9 = kjob_9b.sh's mounts. Volatile: gs14q9.sh brings every output back
set -eu; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -F $F gs02-gs14"; cd /login2-data/leesangjun/SJ/actquant/rloop; R=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9root; M=/dev/shm/aqrl_q9; W=/SSD/actquant_rloop; H=/SSD/actquant_rloop/e185
$S "mkdir -p $M/root $M/tmp && cp -r $H/rloop $M/rloop"
tar cf - $(ls -d experiments/*/code) | $S "tar xf - -C $M/rloop"; tar cf - -C /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0067 results | $S "mkdir -p $M/rloop/experiments/E-0067 && tar xf - -C $M/rloop/experiments/E-0067"
tar cf - -C $R . | $S "tar xf - -C $M/root"
$S "docker run -d --name aqrl_q9 --gpus all --ipc=host --user 1002:1002 -v $H/assets:$W -v /SSD/huggingface:/SSD/huggingface:ro -v $M/root/E-0191:$W/E-0191 -v $M/root/E-0194:$W/E-0194 -v $M/root/E-0190/out/basis_all:$W/E-0190/out/basis_all -v $M/root/E-0194/q9/q35_9b_w4awqclipstd_bf16:$W/models/q35_4b_w4awqclipstd_bf16 -v $M/rloop:$W/work/rloop -v $H/search_tf5:$W/work/search_tf5 -v $M/tmp:/tmp actquant:tf5-gs15 sleep infinity; du -sh $M; docker exec aqrl_q9 ls $W/E-0194/q9 /SSD/huggingface/Qwen/Qwen3.5-9B; free -g | head -2"
echo SETUP DONE
