# E-0076 environment: E-0068's env.sh, with E-0076/code first on the path (arms76, gsm76 reuse E-0068/code modules).
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export E76=/SSD/actquant_rloop/work/rloop/experiments/E-0076
export PYTHONPATH=$E76/code:$PYTHONPATH
export QROOT=/SSD/huggingface/actquant_E-0076/qweights
export ARPY=/SSD/actquant_rloop/venvs/e76ar/bin/python
