#!/bin/bash
# push code/ to gs15 /SSD/actquant_rloop/E-0163/code
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0163 && tar cf - code | ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -c "cd /SSD/actquant_rloop/E-0163 && tar xf - && chmod +x code/job163.sh code/serve163.sh code/run7.sh"'
