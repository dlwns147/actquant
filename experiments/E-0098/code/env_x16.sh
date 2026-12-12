# exec_16: engine98t code (copy of the cluster code/ pushed to gs15 e98t_code) in front of the gs15 checkout env; KV group 128.
source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh
export E98C=/SSD/actquant_rloop/work/e98t_code/code
export PYTHONPATH=$E98C:$PYTHONPATH
export E98_KVG=${E98_KVG:-128}
export E100C=/SSD/actquant_rloop/work/e100j_code/code
