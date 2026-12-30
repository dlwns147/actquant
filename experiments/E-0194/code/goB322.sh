#!/bin/bash
# goB322.sh: when the set B prices are in, makes the i20 (B) queues (mk322p.py), pushes them to gs14 and launches 24 texts: 8K on Slurm A100, 4K on gs14, two a card
cd /login2-data/leesangjun/SJ/actquant/rloop; C=experiments/E-0194/code; X=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf
for r in 4217 4218 4219 4220; do until grep -q ^EXIT experiments/E-0194/runs/r$r/log.txt; do sleep 10; done; tail -n 1 experiments/E-0194/runs/r$r/log.txt | grep -q "^EXIT 0" || { echo r$r failed; exit 1; }; done
(cd $C && python3 mk322p.py) | tee $C/mk322p.txt || exit 1
[ -s $D/E-0191/specs/rr322p8k_7.json ] || exit 1
(cd $D && tar cf - E-0191/specs/rr322p*.json) | ssh -F $F gs02-gs14 "tar xkf - -C /SSD/actquant_rloop/e185/assets" 2>/dev/null
for i in 0 2 4 6; do python3 scripts/lab.py run E-0194 --gpus 1 --on gs14 --hours 1 --note "i20 (B), (C): real queues with the stored-path price, 4K .50 and .60, texts $i, $((i+1)) (rules in mk322p.py)" -- bash $PWD/$C/gs14pair.sh '{gpu}' "k322n.sh rr322p50_$i rr322p60_$i" "k322n.sh rr322p50_$((i+1)) rr322p60_$((i+1))" </dev/null 2>&1 | tail -n 1 | cut -c1-100; done
for i in 0 2 4 6; do python3 scripts/lab.py run E-0194 --gpus 1 --hours 1.2 --elsewhere "user 12-31: use Slurm as much as possible" --note "i20 (B), (C): real queues with the stored-path price, 8K .50, texts $i, $((i+1)) (rules in mk322p.py)" -- env PART=A100-80GB QOS=add_hpgpu EXCL=n119,n95 bash $C/kjobhyb.sh p8k$i "bash $X/k322n.sh rr322p8k_$i & bash $X/k322n.sh rr322p8k_$((i+1)); wait" </dev/null 2>&1 | tail -n 1 | cut -c1-100; done; date
