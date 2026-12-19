# engine env of E-0163 (env163e.sh) pointed at the E-0168 copies in eng/ ; reference-codec execution switches ON
source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh
export X168=/SSD/actquant_rloop/E-0168
export X159=$X168/eng E126C=$X168/eng/e126 A126=$X168/eng E126_PLANDIR=/SSD/actquant_rloop/E-0159/plans
export PYTHONPATH=$X168/code:$X159/code/w3:$X159/code:$X159/c52:$X159/e126:$PYTHONPATH
export E168_QUOT=${E168_QUOT:-1} E163_RC0=${E163_RC0:-1} E168_REFFIT=${E168_REFFIT:-1}
