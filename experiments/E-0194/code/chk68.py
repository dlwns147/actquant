"""chk68.py: step 68 checks: equal leading tokens of KA (all layers clean) against t66_FU, KN (none) against the stored F1u texts; FU against F1u as the scale. Host"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';rd=lambda f:{r['group']:r['gen'] for r in map(json.loads,open(f))};R={}
for i in range(8): R.update(rd(D+f'E-0194/b/F1u_0{i}.jsonl'))
FU=rd(D+'E-0191/out/f/t66_FU_0.jsonl');lead=lambda a,b:next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
for n in('KA','KN'):
    X=rd(D+f'E-0191/out/f/t68_{n}_c.jsonl')
    for m,Y in(('FU',FU),('F1u real',R)): print(n,'against',m,[lead(X[k],Y[k]) for k in X])
print('FU against F1u real',[lead(FU[k],R[k]) for k in list(FU)[:8]])
