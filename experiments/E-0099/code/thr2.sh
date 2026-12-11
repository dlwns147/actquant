# thr2.sh <model> <tag> <blocks> <arms...> [--smoke]  (inside the container, cwd = E-0099); one process per arm, a failed arm does not stop the others
E99=$PWD; M=$1; TAG=$2; BL=$3; shift 3
if [ $M = dense ]; then source ../E-0093/code/env.sh; else source ../E-0098/code/env.sh; fi
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0099/triton PYTHONPATH=$E99/code:$PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /SSD/actquant_rloop/work/search_tf5
rc=0; SM=
for ARM in "$@"; do [ $ARM = --smoke ] && SM=--smoke; done
for ARM in "$@"; do [ $ARM = --smoke ] && continue; python3 -u $E99/code/thr299.py --model $M --arm $ARM --tag $TAG --blocks $BL $SM || { echo "ARM $ARM FAILED"; rc=1; }; done
exit $rc
