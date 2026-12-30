#!/bin/bash
# lcbbox.sh ROWS.jsonl OUT.json (host; ROWS: {id, text}): scores LiveCodeBench programs on gs14 in a throw-away container of our own: no network, code / data read-only, nothing of the project or the storage in sight
set -eu; F=/login2-data/leesangjun/.ssh/origin.conf; H=$(cd "$(dirname "$0")" && pwd); D=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/data; B=/dev/shm/aqrl_lcb; N=aqrl_lcbbox_$$; S="ssh -n -F $F gs02-gs14"
$S "mkdir -p $B/out_$N $B/code"; tar cf - -C $H/lcbbox lcb99.py par.py | ssh -F $F gs02-gs14 "tar xf - -C $B/code"
$S "[ -f $B/data/livecodebench_data/test6.jsonl ]" || (cd $D/.. && tar chf - data/livecodebench_data/test6.jsonl data/livecodebench_code_data) | ssh -F $F gs02-gs14 "tar xf - -C $B"
ssh -F $F gs02-gs14 "cat > $B/out_$N/rows.jsonl" < "$1"
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name $N --network none --cpus 8 --memory 32g --pids-limit 512 --user \$(id -u):\$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v $B/code:/code:ro -v $B/data:/data:ro -v $B/out_$N:/out --entrypoint bash $I -c 'cd /code && timeout 1500 python3 par.py /out/rows.jsonl /out/o.json'"
$S "cat $B/out_$N/o.json" > "$2"; $S "rm -r /dev/shm/aqrl_lcb/out_$N"
