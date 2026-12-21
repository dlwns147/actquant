# E-0185 engine env = E-0184 env184q.sh (E-0180 quad engine env170_quad.sh, E170_DM=1, chunk 128, HX1017 plan, auto_max classes) with the
# E-0184 driver files snapshotted into E-0185/code (br184q.py, br184b.py: byte copies) and codeq/gdn126s.py (E-0180 quad kernel + E-0176 fp32-layer fix).
source /SSD/actquant_rloop/E-0180/code/env170_quad.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0185/code:/SSD/actquant_rloop/E-0185/codeq:/SSD/actquant_rloop/E-0176/code:$PYTHONPATH
export E169_KVW=3 E126_BP=0 E169_CHUNK=128 E168_PLAN=${E168_PLAN:-/SSD/actquant_rloop/E-0183/plans/HX1017.pt} E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0180/eng/auto159.json:auto_max E170_DM=1
