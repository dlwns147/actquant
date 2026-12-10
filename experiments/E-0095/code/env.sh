# E-0095 environment: E-0086's (E-0068 env) with E-0095/code first; weights under /SSD/huggingface/actquant_E-0095.
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export E95=/SSD/actquant_rloop/work/rloop/experiments/E-0095
export PYTHONPATH=$E95/code:$PYTHONPATH
export QROOT=/SSD/huggingface/actquant_E-0095/qweights
export TF5=/SSD/actquant_rloop/work/search_tf5
declare -A MP=( [q35_4b]=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B [q35_2b]=/SSD/huggingface/Qwen/Qwen3.5-2B [q3_4b]=/SSD/huggingface/Qwen/Qwen3-4B [q3_17b]=/SSD/huggingface/Qwen/Qwen3-1.7B )
export PYTHONPATH=$PYTHONPATH:/SSD/actquant_rloop/work/rloop/experiments/E-0093/code:/SSD/actquant_rloop/work/rloop/experiments/E-0089/code
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0095/triton
