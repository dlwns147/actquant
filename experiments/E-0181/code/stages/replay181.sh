source /SSD/actquant_rloop/E-0181/code/stages/env181.sh
cd /SSD/actquant_rloop/E-0181/out
export E181_ARMS=${E181_ARMS:-rtn,quad,r2e}
for c in "a /SSD/actquant_rloop/E-0159/cap/cap_a.pt" "c /SSD/actquant_rloop/E-0169/p1/cap_c24.pt"; do set -- $c
  python3 -u /SSD/actquant_rloop/E-0181/code/dith181.py $2 ref181e_$1.json 512 > ref181e_$1.log 2>&1
done
