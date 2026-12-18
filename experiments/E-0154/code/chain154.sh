#!/bin/bash
# chain154.sh <gpu> "<k>:<i>:<n> ..." : sequential capture jobs (stream k, shard i of n) on one GPU, container aqrl_main
R=/SSD/actquant_rloop; G=$1
for spec in $2; do
  IFS=: read K I N <<< "$spec"
  CELLS=$(python3 $R/E-0154/code/mkcells.py $I $N '')
  LOG=$R/E-0154/logs/E-0154-cap-s$K-sh$I-g$G.log
  bash $R/E-0154/code/run154.sh $G $R/E-0154/out/main_s$K $LOG --stream $R/E-0154/streams/stream$K.pt --gloc $R/E-0154/out/g/gloc_s$K.pt --gfull $R/E-0154/out/g/gfull_s$K.pt --cells $CELLS > $LOG 2>&1
done
