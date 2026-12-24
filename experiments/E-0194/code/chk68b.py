import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/t68_';rd=lambda n:{r['group']:r['gen'] for r in map(json.loads,open(D+n+'.jsonl'))}
for a,b in(('KN_c','cN'),('cM','cL')): X,Y=rd(a),rd(b);print(a,'=',b,all(X[k]==Y[k] for k in X) and len(X)==len(Y)==8,[next((i for i,(p,q) in enumerate(zip(X[k],Y[k])) if p!=q),len(X[k])) for k in X])
