#!/bin/bash
# box306.sh ROWS.jsonl OUT.json (host; ROWS: {id, text}): scores LiveCodeBench programs on gs14 in a throw-away container of our own: no network, code / data read-only, nothing of the project or the storage in sight
set -eu; F=/login2-data/leesangjun/.ssh/origin.conf; H=$(cd "$(dirname "$0")" && pwd); D=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/data; B=/dev/shm/aqrl_lcb; N=aqrl_lcbbox_$$; S="ssh -n -F $F gs02-gs14"
$S "mkdir -p $B/out_$N $B/code"; tar cf - -C $H/lcbbox lcb99.py sc306.py rgload.py | ssh -F $F gs02-gs14 "tar xf - -C $B/code"
$S "[ -f $B/data/livecodebench_data/test6.jsonl ]" || (cd $D/.. && tar chf - data/livecodebench_data/test6.jsonl data/livecodebench_code_data) | ssh -F $F gs02-gs14 "tar xf - -C $B"
ssh -F $F gs02-gs14 "cat > $B/out_$N/rows.jsonl" < "$1"
T=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/tasks306; $S "[ -f $B/data/kor_eval/eval_utils.py ]" || { mkdir -p $T/ship/kor_eval; cp $T/kor/KOR-Bench-main/eval/eval_utils.py $T/ship/kor_eval/; tar xzOf $T/bbeh/b.tgz bbeh-main/bbeh/evaluate.py > $T/ship/bbeh_evaluate.py; (cd $T/ship && tar cf - bbeh_evaluate.py kor_eval -C $T rg/lib) | ssh -F $F gs02-gs14 "tar xf - -C $B/data"; }
I=$($S "docker inspect -f '{{.Config.Image}}' aqrl_e187")
$S "docker run --rm --name $N --network none --cpus 8 --memory 32g --pids-limit 512 --user \$(id -u):\$(id -g) -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -v $B/code:/code:ro -v $B/data:/data:ro -v $B/out_$N:/out --entrypoint bash $I -c 'cd /code && timeout 1500 python3 sc306.py /out/rows.jsonl /out/o.json'"
$S "cat $B/out_$N/o.json" > "$2"; $S "rm -r /dev/shm/aqrl_lcb/out_$N"
