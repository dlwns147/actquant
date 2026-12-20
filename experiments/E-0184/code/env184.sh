# E-0184 engine env = E-0176 serve176.sh row K3P (DB7 plan, K3 g128 KV, 128-token chunk path, reference codec switches of env168e.sh) + ls126 per-row modes (br184.py)
source /SSD/actquant_rloop/E-0168/code/env168e.sh
X=/SSD/actquant_rloop/E-0168
export PYTHONPATH=/SSD/actquant_rloop/E-0184/code:/SSD/actquant_rloop/E-0176/code:$PYTHONPATH
export E169_KVW=3 E126_BP=0 E169_CHUNK=128 E168_PLAN=${E168_PLAN:-/SSD/actquant_rloop/E-0176/plans/DB7.pt} E98T_MARGIN=4 E126_S=1 E126_AUTO=$X/eng/auto159.json:auto_max
