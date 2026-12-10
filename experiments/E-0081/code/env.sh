# E-0081 environment: E-0068's env.sh, with E-0081/code first on the path (arms76, gsm76 reuse E-0068/code modules).
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export E81=/SSD/actquant_rloop/work/rloop/experiments/E-0081
export PYTHONPATH=$E81/code:$PYTHONPATH
export QROOT=/SSD/huggingface/actquant_E-0081/qweights
