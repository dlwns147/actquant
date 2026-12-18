#!/bin/bash
# run a command in container aqrl_main with the vllm env: cx.sh "<cmd>"
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0154; $1'"
