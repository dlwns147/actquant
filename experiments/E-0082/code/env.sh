# E-0082 environment: E-0067's stack (StateQuant, GGA codec, M4B) plus E-0070's runner.
source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh
export E82=/SSD/actquant_rloop/work/rloop/experiments/E-0082
export E70=/SSD/actquant_rloop/work/rloop/experiments/E-0070
export PYTHONPATH=$E82/code:$PYTHONPATH:$E70/code
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=3
