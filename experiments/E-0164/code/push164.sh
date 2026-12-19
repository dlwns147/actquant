#!/bin/bash
# push code/ to gs15 /SSD/actquant_rloop/E-0164/code
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0164 && tar cf - code | ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -c "cd /SSD/actquant_rloop/E-0164 && tar xf - && chmod +x code/job164.sh code/serve164.sh code/run164.sh"'
