#!/bin/bash
# E-0128 p1 known-answer chain on ONE GPU (inside aqrl_main via job128.sh, cwd /SSD/actquant_rloop/E-0128): A0 as student (JSD must be 0), PK-fp32@128 and K3-fp32@128 (bit-equal to E-0124 cells),
# PK-S20@128 (E-0125 fast state path vs E-0124 old path: equal within noise, not bit-equal by design). One plan per launch (schedule / LUT are fixed at start); out ka/cells/*.npz (float64 jsd).
python3 code/mkka128.py ka/plans > /dev/null || exit 1
COM="--traces p6/traces118p6.json --teacher-file p6/teacher_A0.pt --calib calib118.pt --idle-exit 5 --util 0.75 --keep64 --max-plans 1 --out ka/cells"
for spec in "ka_a0 ka_fp32_k4 --kv A0" "ka_pk_fp32_m128 ka_fp32_k4 --kv PK --mb 128" "ka_k3_fp32_m128 ka_fp32_k3 --kv K3 --mb 128" "ka_pk_s20_m128 ka_s20_k4 --kv PK --mb 128 --sched-arm S20"; do
  set -- $spec; name=$1; plan=$2; shift 2
  mkdir -p ka/in_$name; python3 - "$plan" "$name" <<'PY'
import json, sys
d = json.load(open(f'ka/plans/{sys.argv[1]}.json')); d['id'] = sys.argv[2]; json.dump(d, open(f'ka/in_{sys.argv[2]}/{sys.argv[2]}.json', 'w'))
PY
  python -u code/eval128.py $COM --inbox ka/in_$name --tag $name "$@" > logs/$name.log 2>&1; echo "$name rc $?"
done
python3 code/cmp128.py > ka/known_answer.txt 2>&1; cat ka/known_answer.txt
