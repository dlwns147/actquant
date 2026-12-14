#!/bin/bash
# E-0124 dispatcher --then: run the JSD table + picks on gs15, bring queue_acc.json and the table back to experiments/E-0124/results
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0124
$SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0124/code/env124g.sh; cd /SSD/actquant_rloop/E-0124 && python code/ana124.py table > logs/ana124_table.log 2>&1 && python code/ana124.py picks > logs/ana124_picks.log 2>&1; tail -1 logs/ana124_picks.log'" || exit 1
for f in queue_acc.json jsd_table.md picks.json; do $SSH "cat /SSD/actquant_rloop/E-0124/results/$f" > $E/results/$f; done
$SSH "cat /SSD/actquant_rloop/E-0124/results/jsd_table.json" > $E/results/jsd_table.json
