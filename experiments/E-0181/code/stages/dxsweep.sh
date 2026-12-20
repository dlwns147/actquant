# dxsweep.sh : for each "class:mask" arg, eqk (all layers, S steps) of DXS variant vs eng_orig; prints equal/differ + class timing
source /SSD/actquant_rloop/E-0181/code/env171e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0181/out
for cm in "$@"; do c=${cm%%:*}; m=${cm##*:}
  echo "== class $c mask $m"
  EQ_NEW=${EQ_NEWP:-/SSD/actquant_rloop/E-0181/code/var/DXS.py} EQ_PERN="{\"$c\": {\"dx\": $m}}" python3 -u /SSD/actquant_rloop/E-0181/code/eqk171.py eqk_s.json 256 3 all $c 8 2>&1 | grep -E "^DM|^\{" 
done
