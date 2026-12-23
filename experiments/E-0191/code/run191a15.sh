#!/bin/bash
# run191a15.sh smoke | I: step 15. I: dump W5S and HX1017 states at 6,144 (sd_I), then the rule runs of both plans (sr_I). States in the container's /tmp (gone with it); text and logs on the project disk
set -u; cd /SSD/actquant_rloop/E-0191; C=/SSD/actquant_rloop/work/rloop/experiments; O=$C/E-0191/calls; mkdir -p $O/st_out; [ "$E170_DM" = 1 ] || exit 2
export E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_191a E191_ST=/tmp/st PYTHONPATH=$C/E-0190/code:$C/E-0191/code:${PYTHONPATH:-}; mkdir -p $E191_ST; df -h /tmp | tail -1
pl() { case $1 in HX1017) echo /SSD/actquant_rloop/E-0183/plans/HX1017.pt;; *) echo /SSD/actquant_rloop/E-0190/plans/$1.pt;; esac; }
go() { # plan spec out
  L=$O/joblogs/$3.log; E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/$2.json'))['rows']))") E168_PLAN=$(pl $1) python -u $C/E-0191/code/brst191.py --spec specs/$2.json --out $O/st_out/$3.jsonl > $L 2>&1 || { tail -n 15 $L | cut -c1-500; exit 1; }; grep "brst191\|br190\] rsr:" $L | cut -c1-300; echo "$3 ok"; }
if [ $1 = smoke ]; then E191_DUMP=$E191_ST/X.pt go W5S sdx sdx; go W5S srx srx_W5S; go HX1017 srx srx_HX1017; exit; fi
for p in W5S HX1017; do E191_DUMP=$E191_ST/$p.pt go $p sd_$1 sd_$1_$p; done; ls -la $E191_ST; for p in W5S HX1017; do go $p sr_$1 sr_$1_$p; done
