"""mk87r.py: step 87, exact reader (as step 77): items where HX1017 (RSR) and DB7 (DBR), seed 1, both had to be forced at 7,392: the whole text replayed with exact state (lin191, zero law), same tail -> specs/t87r_{0..3}.json. Host"""
import json,glob
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';X={}
for f in glob.glob(R+'d87_[XD]_?.json'):
    for x in json.load(open(f))['rows']: X[x['meta']['arm85'],x['group']]=x
I=sorted(k for n,k in X if n=='DBR' and ('RSR',k) in X);o=[[] for _ in range(4)]
for i,k in enumerate(I):
    for n in('RSR','DBR'): x=X[n,k];x.update(rid=f'{k}@{n}87r',sched=[],actions=['stopq@'+','.join(map(str,range(24)))]);o[i%4].append(x)
for i,x in enumerate(o): json.dump(dict(plan='HX1017',rows=x),open(R+f't87r_{i}.json','w'))
print(len(I),[len(x) for x in o],{t:sum(X['DBR',k]['meta']['task']==t for k in I) for t in('math','zebra')})
