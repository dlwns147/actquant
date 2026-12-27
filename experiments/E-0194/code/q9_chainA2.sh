#!/bin/bash
# q9_chainA2.sh: chain A with the amended exact gate (plan.md, 6 other prompts, Hugging Face against itself as the scale)
A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; H=$C/E-0194/code; Q=$A/E-0194/q9; G=$H/q9_gpu.sh; V=$Q/exact2/verdict.json
if [ ! -f $V ]; then mkdir -p $Q/exact2
 ( export M4B=$Q/q35_9b_w4awqclipstd_bf16 W4Q=$Q/w4-awqclipstd-packed.safetensors E190_TAB=$Q/rsr/rsr_table_all.npz E190_LAM=32 PYTHONPATH=$C/E-0190/code:$C/E-0191/code:$H:${PYTHONPATH:-}
   python -u $H/q9_exact2.py hf > $Q/logs/exact2_hf.log 2>&1 || { tail -n 25 $Q/logs/exact2_hf.log; exit 1; }
   E170_DM=0 E168_PLAN=$Q/plans/U32.pt E93_MF=12 python -u $H/q9_run.py $H/q9_exact2.py eng > $Q/logs/exact2_eng.log 2>&1 || { tail -n 25 $Q/logs/exact2_eng.log; exit 1; }
   grep "q9exact\]" $Q/logs/exact2_eng.log | cut -c1-3000 ) || exit 1
fi
python3 -c "import json,sys;sys.exit(0 if json.load(open('$V'))['PASS'] else 7)" || { echo "exact gate FAIL: stop"; exit 7; }
for a in "8" "8 none"; do bash $G law $a || exit 1; done
bash $G gate8 A2F && bash $G gate8 none
