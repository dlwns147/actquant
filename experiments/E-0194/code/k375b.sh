#!/bin/bash
# k375b.sh (hy375b.py; branches of couples that did not finish are taken out first and run again whole) SPEC (container, one card): hy375.py run SPEC. The same SPEC again completes what is missing. HY_ROWS=n for a smaller card
L=/SSD/actquant_rloop/E-0191/logs/$1.log; python3 $(dirname $0)/part375.py $1 && python3 -u $(dirname $0)/hy375b.py run $1 >> $L 2>&1; grep -v "Loading weights" $L | grep -E "CHECK|trunks done|rows|Error|DONE" | tail -n 14 | cut -c1-900; tail -n 1 $L | grep -q "hy375\] DONE"
