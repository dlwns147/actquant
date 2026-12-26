"""readHK8.py (host, post hoc): N8. H has 3 draws an item (seed 1 on RTX 6000, seed 1 on L40S = K, seed 2), C two, P one (seed 1)"""
import json,random
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';g=lambda n:{y['id'].split('#')[0]:y['value'] for t in('math','zebra') for y in map(json.loads,open(R+f'pu_d40b{n}_{t}.jsonl'))}
H=[g(n) for n in('H1','K1','H2')];C=[g('C1'),g('C2')];P=[g('P1')];S=[g('S1')];I=sorted(H[0]);random.seed(0);m=lambda X,i:sum(x[i] for x in X)/len(X);print('H three draws',*['%.1f'%(sum(h.values())/2) for h in H])
for n,A,Z in(('C - H',C,H),('H - P',H,P),('H - S',H,S)):
    s=[m(A,i)-m(Z,i) for i in I];q=sorted(sum(random.choices(s,k=200))/2 for _ in range(10000));print(n,'%+.1f [%.1f, %.1f]'%(sum(s)/2,q[250],q[9749]))
