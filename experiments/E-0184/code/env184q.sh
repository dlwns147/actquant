# E-0184 Exp 3 engine env = E-0180 quad (env170_quad.sh: E-0180 eng copy with dither modes, E170_DM=1, chunk path) + E-0184/E-0176 code + br184 switches.
source /SSD/actquant_rloop/E-0180/code/env170_quad.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0184/code:/SSD/actquant_rloop/E-0176/code:$PYTHONPATH
export E169_KVW=3 E126_BP=0 E169_CHUNK=128 E168_PLAN=${E168_PLAN:-/SSD/actquant_rloop/E-0183/plans/B2T.pt} E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0180/eng/auto159.json:auto_max E170_DM=1
