#!/bin/bash
# thrq.sh <gpu> <queue file>: lines "METHOD ITEMS CAP N" ; one claim directory per line
X=/SSD/actquant_rloop/E-0160; G=$1; cd $X; mkdir -p claims
while read M IT CAP N; do
  TAG=thr_${M}_${IT}_n${N}; mkdir claims/$TAG 2>/dev/null || continue
  code/job.sh E-0160-$TAG $G 400 $TAG.log code/thr.sh $M $IT $CAP $N $TAG
done < $2
