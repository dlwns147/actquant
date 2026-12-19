#!/bin/bash
# push every file of this folder's code/ to gs15 /SSD/actquant_rloop/E-0170/code (docker exec tar)
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0170/code
tar cf - --exclude=__pycache__ . | ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -c "mkdir -p /SSD/actquant_rloop/E-0170/code /SSD/actquant_rloop/E-0170/out && tar xf - -C /SSD/actquant_rloop/E-0170/code"'
