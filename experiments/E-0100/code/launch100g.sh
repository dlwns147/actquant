#!/bin/bash
# NOT RUN YET (exec_4). Run only after EVERY arm's acceptance passed (results/exec_4/acc.md): moves the 6 arms x 2 parts to engine98g.
# 1) cancel the old Slurm jobs (ids from jobs.jsonl: 1756407-1756412) then record end lines; the gs15 K / K2 / S5 run100 processes are stopped by their exact pids by hand (docker exec aqrl_main kill <pid>).
# 2) relaunch on Slurm RTXPro6000 into raw98g (rows resume by item id; old raw/ is kept and not analysed).
set -eu
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0100
for j in 1756407 1756408 1756409 1756410 1756411 1756412; do scancel $j; done
for r in S-e90 S-new200 Sb-e90 Sb-new200 R-e90 R-new200; do echo "{\"run_id\": \"E-0100-$r\", \"event\": \"end\", \"status\": \"cancelled\", \"note\": \"moved to engine98g (exec_4)\"}" >> jobs.jsonl; done
X=/SSD/actquant_rloop/work/rloop/experiments; N200=$X/E-0097/results/items/new200.json
for a in S S5 Sb R K K2; do for p in e90 new200; do
  it=""; [ $p = new200 ] && it="--items $N200"
  bash code/sjob.sh E-0100-g-$a-$p rtx "python -u $X/E-0100/code/run100g.py --row $a --name ${a}_$p --out /SSD/actquant_rloop/E-0100/raw98g --sel all $it"
done; done
