# E-0087 hybrid environment = E-0078's (E-0068 + E-0074 code, read-only imports).
export E87=/SSD/actquant_rloop/work/rloop/experiments/E-0087 RAW=/SSD/actquant_rloop/E-0087/raw
source /SSD/actquant_rloop/work/rloop/experiments/E-0068/code/env.sh
export PYTHONPATH=$E87/code:$PYTHONPATH:/SSD/actquant_rloop/work/rloop/experiments/E-0074/code
