# E-0093 dense environment = E-0089's (engine85 importable from E-0089/code) with E-0093/code first. cwd of runners = the tf5 tree.
source /SSD/actquant_rloop/work/rloop/experiments/E-0089/code/env.sh
export E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093 RAW93=/SSD/actquant_rloop/E-0093/raw
export PYTHONPATH=$E93/code:$PYTHONPATH:$TF5 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0093/triton
