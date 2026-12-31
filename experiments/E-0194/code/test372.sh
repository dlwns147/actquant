#!/bin/bash
# test372.sh (container, one card): hy372.py against hy363q.py (cmp372.py: what, bars, why). CPU part first (tiny models, minutes), then the card. Log E-0191/logs/t372.log, last line PASS or FAIL
d=$(dirname $0);L=/SSD/actquant_rloop/E-0191/logs/t372.log
{ python3 -u $d/cmp372.py cpu && python3 -u $d/cmp372.py gpu || echo "FAIL test372"; } > $L 2>&1
grep -v 'Loading weights' $L | cut -c1-900; tail -n 1 $L | grep -q '^PASS gpu'
