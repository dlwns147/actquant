#!/bin/bash
# E-0067 full dev run: 5 detached chains (one job each, rules 4-6) on gs15 GPUs 2 3 5 6 7.
#  dev  = 100 GSM8K TRAIN items x {fp, gga-rtn, gga-weyl, gga+pw-rtn, gga+pw-weyl, pace48}, cap 8192, bs 100 (one lockstep batch)
#  he   = HumanEval+ 164 problems x {fp, gga-rtn, gga+pw-rtn}, cap 4096, bs 164 (published-number sanity check)
#  tfA / tfB = teacher-forced recency probe on fp's dev outputs (first 60 items, T 2048, bs 20)
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0067/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0067/results
dev() { echo "python run_dev.py --arm $1 --model \$M4B --bs 100 --max_new_tokens 8192 --out $R/raw/$1.jsonl"; }
he()  { echo "python run_dev.py --task heplus --arm $1 --model \$M4B --bs 164 --max_new_tokens 4096 --out $R/heplus/$1.jsonl"; }
tf()  { echo "python tf_probe.py --fp_rows $R/raw/fp.jsonl --arms $1 --model \$M4B --T 2048 --n 60 --bs 20 --out $R/tf/$2"; }
bash $C/job.sh E-0067-chain-g2 2 "cd \$E67/code && $(dev gga+pw-rtn) && $(he gga+pw-rtn)"
bash $C/job.sh E-0067-chain-g3 3 "cd \$E67/code && $(dev gga+pw-weyl)"
bash $C/job.sh E-0067-chain-g5 5 "cd \$E67/code && $(dev gga-rtn) && $(he gga-rtn)"
bash $C/job.sh E-0067-chain-g6 6 "cd \$E67/code && $(dev gga-weyl) && while [ ! -s $R/raw/fp.info.json ]; do sleep 60; done && $(tf gga+pw-rtn,gga+pw-weyl B)"
bash $C/job.sh E-0067-chain-g7 7 "cd \$E67/code && $(dev fp) && $(dev pace48) && $(tf gga-rtn,gga-weyl,pace48 A) && $(he fp)"
