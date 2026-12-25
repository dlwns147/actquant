"""mk80.py: step 80 specs bA2F_0k, bA2P_0k (seeds of bHC), bA2F2_0k, bA2P2_0k (seeds of bHC2): widths A2, extra loss RES78 while thinking. Host"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a in('A2F','A2P'):
    for z in('','2'):
        n=0
        for k in range(8):
            J=json.load(open(S+f'bHC{z}_{k:02d}.json'));J['plan']='A2'
            for r in J['rows']: r['meta'].update(res=a,gate=1);n+=1;assert r['sched'][0][1]==['rsr'] or ['rsr'] in [q for _,q in r['sched']] or r['actions'],(r['sched'],r['actions'])
            json.dump(J,open(S+f'b{a}{z}_{k:02d}.json','w'))
        print(a+z,n,r['sched'],r['actions'],r['n_end'],sorted(r['meta']))
