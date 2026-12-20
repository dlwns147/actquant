# p3: preflight queue for arms 2-4 (a1 rows kept from p2) + probe queue (random panel subset of MF_arm items, incl. the preflight item, written under main names so main resumes by id)
import json, random
E='/SSD/actquant_rloop/E-0176'; M=json.load(open(f'{E}/lock/panel_math176.json')); pf=json.load(open(f'{E}/items/pf_math.json'))[0]
ARMS={'a1':('K3P','DB7',360),'a2':('K3P','F32',352),'a3':('B16P','DB7',96),'a4':('B16P','F32',96)}
pre=[]; pq=[]
for a,(r,p,n) in ARMS.items():
    if a!='a1':
        for t in ('math','zebra'): pre.append(f'pf_{a}_{t} {r} {E}/plans/{p}.pt {t} 162001 {E}/items/pf_{t}.json {E}/out_pf')
    rest=[x for x in M if x['id']!=pf['id']]; random.Random(5).shuffle(rest)
    sub=[pf]+rest[:n-1]; json.dump(sub,open(f'{E}/items/probe_{a}_math.json','w'))
    pq.append(f'{a}_math_s1 {r} {E}/plans/{p}.pt math 162001 {E}/items/probe_{a}_math.json {E}/out')
open(f'{E}/queue_pf3.txt','w').write('\n'.join(pre)+'\n'); open(f'{E}/queue_probe.txt','w').write('\n'.join(pq)+'\n')
print(open(f'{E}/queue_pf3.txt').read(), open(f'{E}/queue_probe.txt').read())
