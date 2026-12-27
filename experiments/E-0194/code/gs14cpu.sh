#!/bin/bash
# gs14cpu.sh LOG 'CMD' [FILE ...]: CPU test on gs14 (container aqrl_e187, no GPU visible, 8 threads, nice 19, at most 15 min), at once; the CPU queues waited 1 to 4 h (12-27 17:52)
# FILE = names in this code folder to push first; a file that is there with other content is replaced only when its name has 159 or a later step (queued runs read the others)
# CMD runs with $A = /SSD/actquant_rloop, $C = the code folder there, env187 and the import paths set, cwd $A/E-0191
set -u; L=$1 cmd=$2; shift 2; H=$(cd "$(dirname "$0")" && pwd); S="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; T=/SSD/actquant_rloop/e185/rloop/experiments/E-0194/code
for f in "$@"; do a=$(md5sum < "$H/$f" | cut -c1-32) || exit 2; b=$($S -n "md5sum < $T/$f 2>/dev/null" | cut -c1-32); [ "$a" = "$b" ] && continue
 [ -z "$b" ] || [ "$b" = d41d8cd98f00b204e9800998ecf8427e ] || [[ $f =~ (159|16[0-9]) ]] || { echo "$f differs on gs14 and queued runs may read it: give the new version a new name"; exit 3; }
 $S "cat > $T/$f.new && mv $T/$f.new $T/$f" < "$H/$f" || exit 2; done
printf '%s\n' 'A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; cd $X/E-0098 && source code/env.sh > /dev/null; cd $A/E-0187 && source code/env187.sh > /dev/null; cd $A/E-0191' \
 'export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0191/code:$X/E-0190/code:$X/E-0187/code:${PYTHONPATH:-}' "$cmd" | $S "docker exec -i aqrl_e187 nice -n 19 timeout 900 bash -s" > "$L" 2>&1; rc=$?; echo "rc $rc" >> "$L"; tail -n 5 "$L"; exit $rc
