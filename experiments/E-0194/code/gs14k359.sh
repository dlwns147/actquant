#!/bin/bash
# gs14k359.sh GPU NAME (host): k359.sh on Qwen2.5-7B-Instruct in a throw-away container; the user's search/ model + quant code is laid beside as it stands today
G=$1; K=$2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185; A=/SSD/actquant_rloop; U=$R/usr_search_359
$S "mkdir -p $U"; tar cf - -C /login2-data/leesangjun/SJ/actquant/search --exclude __pycache__ --exclude build --exclude '*.so' model quant/kivi_utils $(cd /login2-data/leesangjun/SJ/actquant/search && ls quant/__init__.py 2>/dev/null) | ssh -F $F gs02-gs14 "tar xf - -C $U"
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name aqrl_an359 --gpus device=$G --ipc host --network none --user \$(id -u):\$(id -g) -e HOME=/tmp -e USER=lab -e USE_HUB_KERNELS=0 --tmpfs /tmp:rw,exec,size=8g,mode=1777 -v $U:/usr_search:ro -v /SSD/huggingface:/hfm:ro -v $R/qwen/Qwen3.5-4B:/q35:ro -v $R/assets:$A -v $R/rloop:$A/work/rloop:ro --entrypoint bash $I $A/work/rloop/experiments/E-0194/code/k359.sh > $R/assets/E-0191/logs/$K.log 2>&1; grep -v 'it/s' $R/assets/E-0191/logs/$K.log | tail -n 90 | cut -c1-400"
$S "[ \$(grep -c 'km359. DONE' $R/assets/E-0191/logs/$K.log) = 3 ]"
