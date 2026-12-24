"""mk68.py: step 68 specs t68_{K0,K1,K2}_{0..3}.json + checks t68_{KA,KN}_c.json (all / no layers clean, 8 rows, 400 tokens). Host"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';L=lambda a,b:','.join(map(str,range(a,b)));A=dict(K0=L(0,8),K1=L(8,16),K2=L(16,24),KA=L(0,24),KN=None)
for n,l in A.items():
    for i in range(4) if n[1] in '012' else (0,):
        J=json.load(open(S+f't66_FU_{i}.json'));o=[]
        for r in J['rows'][:None if n[1] in '012' else 8]: o.append(dict(r,rid=r['group']+'_'+n,actions=[],sched=[[1,['rsr']]]+([[2,['stopq@'+l]]] if l else []),n_end=4200 if n[1] in '012' else 400,meta=dict(r['meta'],plan=n)))
        json.dump(dict(plan='F1',rows=o),open(S+(f't68_{n}_{i}.json' if n[1] in '012' else f't68_{n}_c.json'),'w'));print(n,i,len(o))
