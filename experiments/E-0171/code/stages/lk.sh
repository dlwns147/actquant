# lk.sh : sweep launch options for class 2 (timing + bit check vs eng_orig)
source /SSD/actquant_rloop/E-0171/code/env171e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0171/out
for lk in "$@"; do echo "== $lk"; E171_LK="{\"2\": $lk}" python3 -u /SSD/actquant_rloop/E-0171/code/eqk171.py eqk_lk.json 256 2 5,17 2 8 2>&1 | grep -v DIFF | tail -3; done
