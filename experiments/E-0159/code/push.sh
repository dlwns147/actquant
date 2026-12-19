#!/bin/bash
# push.sh: experiments/E-0159/code -> gs15 /SSD/actquant_rloop/E-0159/code (docker exec tar; host user cannot write)
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0159/code && for f in *.py *.sh; do python3 -m py_compile $f 2>/dev/null || [ "${f##*.}" = sh ] || { echo "COMPILE FAIL $f"; exit 1; }; done
find . -maxdepth 2 -name __pycache__ -prune -o -type f \( -name '*.py' -o -name '*.sh' \) -print | tar -cf - -T - | ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 "docker exec -i aqrl_main tar -C /SSD/actquant_rloop/E-0159/code -xf -" && echo pushed
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0159 && cp code/arms126.py code/w3/gdn126.py code/w3/gdn126s.py e126/ && echo synced e126'"
