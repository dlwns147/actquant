# E-0171 engine env: E-0168's env (env168e.sh) pointed at the E-0171 copies (eng/ = gdn126s + engine98y with the dither modes, code168/ = copy of E-0168/code, p1/ = E-0169 p1 chunk path), codec switches as E-0168
source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh
export X171=/SSD/actquant_rloop/E-0181 X168=/SSD/actquant_rloop/E-0168
export X159=$X171/${ENGDIR:-eng} E126C=$X171/${ENGDIR:-eng}/e126 A126=$X171/${ENGDIR:-eng} E126_PLANDIR=/SSD/actquant_rloop/E-0159/plans
export PYTHONPATH=$X171/code:$X171/code168:$X159/code/w3:$X159/code:$X159/c52:$X159/e126:$X171/p1:$PYTHONPATH
export E168_QUOT=${E168_QUOT:-1} E163_RC0=${E163_RC0:-1} E168_REFFIT=${E168_REFFIT:-1}
