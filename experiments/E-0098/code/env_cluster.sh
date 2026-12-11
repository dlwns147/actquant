# E-0098 on the cluster (host side, sourced by slurm98.sbatch / sjob.sh). The experiment code and the env chain (env.sh -> E-0096 -> E-0091 -> E-0093 -> E-0090 -> E-0068)
# hard-code gs15 paths, in Python too; instead of editing them, the cluster folders are mounted AT those paths inside the tf5 container, where `source code/env.sh` runs unchanged.
PROJ=/login2-data/leesangjun/SJ/actquant/rloop
ASSETS=/data-store1/leesangjun/SSD/SJ/actquant_rloop          # container /SSD/actquant_rloop (E-0054, E-0067, E-0091, E-0097, E-0098; work/, models/ are mount points)
HFC=/data-store1/leesangjun/SSD/huggingface                   # container /SSD/huggingface (read-only): actquant_E-0093, actquant_E-0095
M4B_HOST=$HFC/Qwen/Qwen3.5-4B
TF5_HOST=$ASSETS/E-0098/search_tf5                            # gs15 snapshot of search_tf5; /login2-data/leesangjun/SJ/actquant/search_tf5 is stale and not used
IMAGE=actquant:tf5-gs15
IMAGE_TAR=/data-store1/leesangjun/images/actquant_tf5_261208.tar
MOUNTS="-v $ASSETS:/SSD/actquant_rloop -v $HFC:/SSD/huggingface:ro -v $M4B_HOST:/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B:ro \
 -v $PROJ:/SSD/actquant_rloop/work/rloop -v $TF5_HOST:/SSD/actquant_rloop/work/search_tf5 -v $ASSETS/E-0067/results:/SSD/actquant_rloop/work/rloop/experiments/E-0067/results:ro"
