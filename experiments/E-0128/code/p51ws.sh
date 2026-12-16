#!/bin/bash
# E-0128 p51 worker (gs15 aqrl_main or Slurm vllm_job.sbatch container; cwd-independent). usage: p51w.sh <gpu> <first shard> <last shard>.
# Claims shards p51/shards/h<NN>.txt (64 head-unit tags) by mkdir p51/claims/<s>; cells -> p51/cells. gs15 and Slurm assets are different filesystems: Slurm takes shards 0-23, gs15 24-47.
G=$1; A=$2; Z=$3; X=/SSD/actquant_rloop/E-0128; cd $X || exit 1; mkdir -p p51/claims p51/cells logs
for i in $(seq $Z -1 $A); do S=$(printf h%02d $i); mkdir p51/claims/$S 2>/dev/null || continue
  bash code/p51us.sh $G p51/shards/$S.txt p51/cells; rc=$?
  if [ $rc -ne 0 ]; then rmdir p51/claims/$S; exit $rc; fi
done
