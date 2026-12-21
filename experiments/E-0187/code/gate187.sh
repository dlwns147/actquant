#!/bin/bash
# gate187.sh GPU : E-0187 stage-2 gate in container aqrl_e187 on gs14 GPU G (refuses a GPU showing >= 100 MiB), blocking; outputs copied back to the
# cluster E-0187 tree. Steps: (1) qtest187 kernel tests (a) 9-write zero-state commit, (b) 2 cycles x per-row phases vs the hook reference, (c) p=1
# bitwise vs gdn126s, on the synthetic all-width layer + all 24 HX1017 layers, and (a) on the pre-fix kernel (expected to fail: shows the detector);
# (2) gen187 HX and Q9, 2 prompts x 64 decode steps, graph mode, E126_LS=0: packed allocation, phase checks, Q9 logits dump; (3) par187 engine-Q9 vs
# hook-Q9 parity (eager, forced on the Q9 tokens) + eager-vs-graph identity; (4) gatesum187 -> out/gate187.json (PASS / FAIL with reasons).
G=$1; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0187; C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187
$S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d \" \"); [ \$u -lt 100 ] || { echo GPU $G busy; exit 3; }; source code/env187.sh && export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0187/triton_gate && mkdir -p out logs && rc=0
python -u code/qtest187.py out/qtest187_gpu.json --layers synth,all --orig prefix/gdn187k_prefix.py > logs/qtest187_gpu.log 2>&1 || rc=1
E126_LS=0 E93_MF=2 python -u code/gen187.py --spec specs/gate2.json --out out/gate_hx.jsonl --arm HX --max-steps 64 > logs/gate_hx.log 2>&1 || rc=1
E126_LS=0 E93_MF=2 python -u code/gen187.py --spec specs/gate2.json --out out/gate_q9.jsonl --arm Q9 --max-steps 64 --dump-logits out/gate_q9.lsm.pt > logs/gate_q9.log 2>&1 || rc=1
E93_MF=4 python -u code/par187.py --spec specs/gate2.json --hist out/gate_q9.jsonl --cmp out/gate_q9.lsm.pt --out out/gate_par.json --steps 64 > logs/gate_par.log 2>&1 || rc=1
python code/gatesum187.py out > logs/gate187sum.log 2>&1; grc=\$?; cat logs/gate187sum.log; rm -rf /SSD/actquant_rloop/E-0187/triton_gate; [ \$rc = 0 ] && exit \$grc; exit 1'"; rc=$?
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/qtest187_gpu.json out/gate_* out/gate187.json logs/qtest187_gpu.log logs/gate_*.log logs/gate187sum.log 2>/dev/null" | tar xf - -C $C
exit $rc
