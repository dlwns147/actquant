s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/run179s.sh').read()
assert s.count('q179b[NG][01])')==1
s=s.replace('q179b[NG][01])','q179c[NG][0-3])')
open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/run179c.sh','x').write(s)
