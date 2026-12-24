"""mk194b2.py: step 28 specs. Recorded benchmark runs of DB7 7 MB (E-0190 *DBR_0k: 88 MATH + 546 ZebraLogic, KV 3 bit) + HX1017's loss of old content in its 22 heads (array D22 of RES16.npz) -> E-0191/specs/bD22_*.json; seeds and prompts must equal the HF / RSR specs"""
import json,glob
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';F=[f for f in sorted(glob.glob(R+'E-0190/specs/s*DBR_0?.json'))];print([f.split('/')[-1] for f in F]);assert len(F)==8;H={}
for k in range(8):
    for r in json.load(open(R+f'E-0191/specs/bHF_{k:02d}.json'))['rows']: H[r['group']]=(r['seed'],r['prompt_ids'],r['n_end'])
n=0
for f in F:
    J=json.load(open(f));k=f.split('_')[-1][:2];assert J['plan']=='DB7',J['plan']
    for r in J['rows']: assert r['sched'][0][1]==['rsr'] and H[r['group']]==(r['seed'],r['prompt_ids'],r['n_end']);r['meta']=dict(r['meta'],res='D22');n+=1
    json.dump(J,open(R+f'E-0191/specs/bD22_{k}.json','w'))
print(n)
