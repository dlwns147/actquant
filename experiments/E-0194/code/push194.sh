#!/bin/bash
# push194.sh NAME..: outputs of runs that ended in Slurm (NAME without the leading b, as in E-0194/b/NAME.jsonl) and their logs -> gs14, where the graders run. Files already there are kept
D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf; cd $D || exit 2; L=()
for n in "$@"; do ls E-0194/b/$n.jsonl E-0194/b/$n.jsonl.j107.npz > /dev/null || exit 3; L+=(E-0194/b/$n.jsonl*); for g in E-0191/logs/$n.log E-0191/logs/b$n.log; do [ -f $g ] && L+=($g); done; done
tar cf - "${L[@]}" | ssh -F $F gs02-gs14 "tar xf - --skip-old-files -C /SSD/actquant_rloop/e185/assets" && echo "pushed ${#L[@]} files of $# runs"
