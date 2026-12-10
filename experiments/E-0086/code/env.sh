# E-0086 environment: E-0068's env.sh, with E-0086/code first on the path (arms76, gsm76 reuse E-0068/code modules).
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export E86=/SSD/actquant_rloop/work/rloop/experiments/E-0086
export PYTHONPATH=$E86/code:$PYTHONPATH
export QROOT=/SSD/huggingface/actquant_E-0086/qweights
