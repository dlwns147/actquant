source /SSD/actquant_rloop/E-0181/code/stages/env181.sh
for ly in 5 17; do python3 -u /SSD/actquant_rloop/E-0181/code/chk181.py /SSD/actquant_rloop/E-0181/code/var/PR2H.py $ly > /SSD/actquant_rloop/E-0181/out/chk181_L$ly.log 2>&1; echo "L$ly: $(grep -E 'decode:|encode:|rror' /SSD/actquant_rloop/E-0181/out/chk181_L$ly.log | tr '\n' ' ')" >> /SSD/actquant_rloop/E-0181/out/chain181.log; done
