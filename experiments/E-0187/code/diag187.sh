#!/bin/bash
# diag187.sh GPU : E-0187 r10 parity-failure diagnostic (debug 12-22) in container aqrl_e187 on gs14 GPU G (refuses a GPU showing >= 100 MiB), blocking.
# (1) graph vs eager at the SAME MF (2) for HX and Q9 + a Q9 graph rerun (run-to-run determinism): gen187 --dump-logits, compared by cmplsm187;
# (2) par187d --arm Q9 and --arm HX (rows E/P/U/T/R per prompt, MF 10, forced on the r10 Q9 tokens): row independence (P), free trajectory (U =
#     the r10 comparison), tied GDN inputs (T), tied + per-step state re-sync (R = one-step parity), per layer / width / step.
# Pushes par187d.py + cmplsm187.py to the gs14 E-0187 tree first and logs md5s of the files the r10 gate used (both sides).
G=$1; S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14"; R=/SSD/actquant_rloop/e185/assets/E-0187; C=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187
L=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187
tar cf - -C $L/code par187d.py cmplsm187.py | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "tar xf - -C $R/code" || exit 2
echo "local md5:"; (cd $L && md5sum code/par187d.py code/cmplsm187.py code/gen187.py code/hook187.py code/par187.py code/br185.py codeq/gdn187k.py codeq/gdn126s.py)
echo "gs14 md5:"; $S "cd $R && md5sum code/par187d.py code/cmplsm187.py code/gen187.py code/hook187.py code/par187.py code/br185.py codeq/gdn187k.py codeq/gdn126s.py"
$S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d \" \"); [ \$u -lt 100 ] || { echo GPU $G busy; exit 3; }; source code/env187.sh && export CUDA_VISIBLE_DEVICES=$G TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0187/triton_diag && mkdir -p out logs && rc=0
for a in HX Q9; do
E126_LS=0 E93_MF=2 python -u code/gen187.py --spec specs/gate2.json --out out/diag_\${a}_g.jsonl --arm \$a --max-steps 64 --dump-logits out/diag_\${a}_g.lsm.pt > logs/diag_\${a}_g.log 2>&1 || rc=1
E126_LS=0 E93_MF=2 python -u code/gen187.py --spec specs/gate2.json --out out/diag_\${a}_e.jsonl --arm \$a --max-steps 64 --no-graph --dump-logits out/diag_\${a}_e.lsm.pt > logs/diag_\${a}_e.log 2>&1 || rc=1
python -u code/cmplsm187.py out/diag_\${a}_g.lsm.pt out/diag_\${a}_g.jsonl out/diag_\${a}_e.lsm.pt out/diag_\${a}_e.jsonl out/diag_cmp_\${a}_graph_vs_eager.json > logs/diag_cmp_\${a}.log 2>&1 || rc=1
done
python -u code/cmplsm187.py out/gate_q9.lsm.pt out/gate_q9.jsonl out/diag_Q9_g.lsm.pt out/diag_Q9_g.jsonl out/diag_cmp_Q9_graph_rerun.json > logs/diag_cmp_Q9_rerun.log 2>&1 || rc=1
for a in Q9 HX; do
E93_MF=10 python -u code/par187d.py --arm \$a --spec specs/gate2.json --hist out/gate_q9.jsonl --out out/diag_par_\$a.json --steps 64 > logs/diag_par_\$a.log 2>&1 || rc=1
done
rm -rf /SSD/actquant_rloop/E-0187/triton_diag; rm -f out/diag_*.lsm.pt; grep -h \"par187d\\]\" logs/diag_par_*.log | tail -40; exit \$rc'"; rc=$?
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "cd $R && tar cf - out/diag_* logs/diag_* 2>/dev/null" | tar xf - -C $C
exit $rc
