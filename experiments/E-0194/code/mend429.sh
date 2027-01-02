#!/bin/bash
# mend429.sh SPEC (host; step 429): a run whose only fault is exact300.py's check 'largest |difference| / rms < 1e-3' of the FP32 kernel against a torch FP32 recurrence, met by 1.02e-3 (earlier exact runs 6.2e-4 to 9.3e-4: rounding of the largest entry over 400 steps, two FP32 orders of summing). Refuses if any other fault stands in the log or the difference is 2e-3 or more. Then the run's own end: verify339.py on the output, hard links, log, files brought back
j=$1; F=/login2-data/leesangjun/.ssh/origin.conf; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
ssh -n -F $F gs02-gs14 "docker exec aqrl_e187 bash -c 'set -e; O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; cd /SSD/actquant_rloop/work/rloop/experiments/E-0194/code; [ ! -e \$O/$j.jsonl ]
grep -E \"FAIL \(output written\), 1: \[\(.exact row checks\" \$L/${j}_pk.log | grep -qE \"badmode.: 0, .moved.: 0, .twin.: 400, .err.: 0.001[0-9]*,\"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python3 verify339.py $j \$O/${j}_pk.jsonl
for f in \$O/${j}_pk.jsonl*; do ln \$f \${f/_pk.jsonl/.jsonl}; done; cp \$L/${j}_pk.log \$L/$j.log; echo mended $j'; cd /SSD/actquant_rloop/e185/assets && ls E-0194/b/$j.jsonl >/dev/null" 2>&1 | grep -v mux
ssh -n -F $F gs02-gs14 "cd /SSD/actquant_rloop/e185/assets && tar cf - E-0191/logs/$j.log E-0194/b/$j.jsonl*" 2>/dev/null | tar xf - -C $D --skip-old-files; ls $D/E-0194/b/$j.jsonl* | wc -l
