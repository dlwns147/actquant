import json
E='/SSD/actquant_rloop/E-0176'; M=json.load(open(f'{E}/lock/panel_math176.json')); Z=json.load(open(f'{E}/lock/panel_zebra176.json'))
pm=[x for x in M if x['stratum']=='Level 3' and x['rank']==0]; pz=[x for x in Z if x['subject']=='3*3' and x['rank']==0]
json.dump(pm,open(f'{E}/items/pf_math.json','w')) if __import__('os').makedirs(f'{E}/items',exist_ok=True) is None else 0; json.dump(pz,open(f'{E}/items/pf_zebra.json','w'))
ARMS={'a1':('K3P','DB7'),'a2':('K3P','F32'),'a3':('B16P','DB7'),'a4':('B16P','F32')}
open(f'{E}/queue_pf.txt','w').write(''.join(f'pf_{a}_{t} {r} {E}/plans/{p}.pt {t} 162001 {E}/items/pf_{t}.json {E}/out_pf\n' for a,(r,p) in ARMS.items() for t in ('math','zebra')))
# main queue: order = a4 first (reference lengths), then a2, a3, a1; seeds interleaved; math + zebra full panel
q=[]
for s,sd in ((1,162001),(2,162002)):
    for a in ('a4','a1','a2','a3'):
        r,p=ARMS[a]
        for t in ('math','zebra'): q.append(f'{a}_{t}_s{s} {r} {E}/plans/{p}.pt {t} {sd} {E}/lock/panel_{t}176.json {E}/out')
open(f'{E}/queue_main.txt','w').write('\n'.join(q)+'\n'); print(open(f'{E}/queue_pf.txt').read()); print(len(q))
