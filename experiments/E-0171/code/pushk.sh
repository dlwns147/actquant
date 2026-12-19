#!/bin/bash
# pushk.sh : copy the edited kernel (code/gdn126s.py) into BOTH eng copies on gs15, plus code dir
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0171/code && bash push.sh && ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main bash -c "cd /SSD/actquant_rloop/E-0171; cp code/kernel/gdn126s_final.py eng/e126/gdn126s.py; cp code/kernel/gdn126s_final.py eng/code/w3/gdn126s.py; python3 -m py_compile code/*.py eng/e126/gdn126s.py && echo pushed"'
