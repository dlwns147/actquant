"""readHK.py (host, post hoc pooling): N4, H and K (= H on L40S) averaged (4 draws an item) against O and P (2 draws)"""
import json,random
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';V={a:{y['id']:y['value'] for t in('math','zebra') for y in map(json.loads,open(R+f'pu_d40a{a}_{t}.jsonl'))} for a in 'HKOPS'}
I=sorted({k[:-2] for k in V['H']});m=lambda a,i:(V[a][i+'#1']+V[a][i+'#2'])/2;random.seed(0)
for y in 'OPS':
    s={i:(m('H',i)+m('K',i))/2-m(y,i) for i in I};q=sorted(sum(random.choices(list(s.values()),k=len(I)))/len(I)*100 for _ in range(10000));print('(H + K) / 2 -',y,'%+.1f [%.1f, %.1f]'%(sum(s.values())/len(I)*100,q[250],q[9749]))
