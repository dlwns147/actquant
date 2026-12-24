"""mk69.py: step 69 specs t69_{J1,J2}_{0..3}.json = t68_{K1,K2} with arm names changed. Host"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for n,k in(('J1','K1'),('J2','K2')):
    for i in range(4):
        J=json.load(open(S+f't68_{k}_{i}.json'))
        for r in J['rows']: r['rid']=r['group']+'_'+n;r['meta']['plan']=n
        json.dump(dict(plan='HX1017',rows=J['rows']),open(S+f't69_{n}_{i}.json','w'));print(n,i,len(J['rows']),J['rows'][0]['sched'])
