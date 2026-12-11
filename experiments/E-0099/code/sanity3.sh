# sanity3.sh <model> <tag> <arms> [--smoke] : exec_3 sanity (B1 vs max-B, Tmax short vs full, stored vs fake oracle) for each arm; one process per arm (thr299 loading).
E99=$PWD; M=$1; TAG=$2; ARMS=$3; SM=${4:-}
if [ $M = dense ]; then source ../E-0093/code/env.sh; else source ../E-0098/code/env.sh; fi
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0099/triton PYTHONPATH=$E99/code:$PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /SSD/actquant_rloop/work/search_tf5
rc=0
for ARM in $ARMS; do python3 -u $E99/code/sanity399.py --model $M --arm $ARM --tag $TAG $SM || { echo "ARM $ARM FAILED"; rc=1; }; done
exit $rc
