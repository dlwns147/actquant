cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code; python3 mk243u.py > ../mk243u.log 2>&1 || exit 1
D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; cd $D && tar cf - E-0191/specs/q179c50V_u[1-8].json | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "tar xf - -C /SSD/actquant_rloop/e185/assets" && echo PUSHED
