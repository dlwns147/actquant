#!/bin/bash
# E-0178 calibration pipeline (one GPU, Slurm or gs15 container): per trace: capture (cap178.sh) -> B1 replay of all 24 GDN layers (rep178.py, --rtn2) -> delete the captures (disk). usage: cal178.sh "<traces>"
R=/SSD/actquant_rloop/E-0178; source /SSD/actquant_rloop/E-0128/code/env128g.sh; export TRITON_CACHE_DIR=$R/triton_rep PYTHONPATH=/SSD/actquant_rloop/E-0163/code:$PYTHONPATH TRITON_F32_DEFAULT=ieee
mkdir -p $R/rep
for k in $1; do
  [ -f $R/WT_norm.pt ] && EX="" || EX="--val --dump-w"
  [ -f $R/cap/t${k}_L23.pt ] || bash $R/code/cap178.sh "$k" "$EX" || exit 1
  [ -f $R/cap/WT_norm.pt ] && mv $R/cap/WT_norm.pt $R/WT_norm.pt
  VAL=""; [ -f $R/cap/t${k}_val.pt ] && VAL="--val $R/cap/t${k}_val.pt"
  python3 -I -u $R/code/rep178.py --layers $(seq -s, 0 23) --traces $k --capdir $R/cap --out $R/rep --wtn $R/WT_norm.pt --rtn2 $VAL || exit 2
  rm -f $R/cap/t${k}_L*.pt $R/cap/t${k}_val.pt
done
