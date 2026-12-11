# thr.sh <model> <arm> [--smoke]  (inside the container, cwd = E-0099)
E99=$PWD
if [ $1 = dense ]; then source ../E-0093/code/env.sh; else source ../E-0098/code/env.sh; fi
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0099/triton PYTHONPATH=$E99/code:$PYTHONPATH
cd /SSD/actquant_rloop/work/search_tf5 && python3 -u $E99/code/thr99.py --model $1 --arm $2 ${3:-}
