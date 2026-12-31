"""mk339b.py (host): q179kvEF = q179kvEE, q179kvZF = q179kvZ4, each with three CARRIER rows (kind C8, texts 0, 1, 2 again, rid cnt_900.. to be left out by readers): r4409 died because a batch in which every row has an exact state installs no prompt counter (refill162c.py:173). One carrier a wave: 103 rows, 35 slots, places 0, 35, 70 of the order (all rows end at the same length)"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';C8=json.load(open(P+'q179kvC8.json'))['rows']
for a,b in(('EE','EF'),('Z4','ZF')):
    D=json.load(open(P+f'q179kv{a}.json'));R=D['rows'];assert len({r['meta']['len0'] for r in R+C8[:3]})==1
    for k in range(3): x=json.loads(json.dumps(C8[k]));x['rid']=x['rid'].replace(f'cnt_00{k}',f'cnt_90{k}');x['group']=x['group'].replace(f'00{k}',f'90{k}');R.insert(35*k,x)
    D['mf']=35;assert len({r['rid'] for r in R})==103;json.dump(D,open(P+f'q179kv{b}.json','x'));print(b,len(R),[R[i]['rid'] for i in(0,1,35,70)])
