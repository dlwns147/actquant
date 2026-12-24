"""mk194b1.py: step 26 specs. The recorded benchmark runs of HX1017 at 7 MB (E-0190 s2RSR_*: 88 MATH + 546 ZebraLogic, KV 3 bit) + 5 % loss of old content in the 77 slowest heads (array HF of RES23.npz, realised loss checked in r252) -> E-0191/specs/bHF_*.json; nothing else changed"""
import json,glob,collections
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';n=collections.Counter();c=0
for f in sorted(glob.glob(R+'E-0190/specs/s2RSR_*.json')):
    k=f.split('_')[-1][:-5]
    if not k.isdigit(): print('skip',f);continue
    J=json.load(open(f));print(k,J.get('plan'),len(J['rows']),{q:(v if len(str(v))<50 else '..') for q,v in J['rows'][0].items()} if c==0 else '');c+=1
    for r in J['rows']: assert r['sched'] and r['sched'][0][1]==['rsr'],r['sched'];r['meta']=dict(r['meta'],res='HF');n[r['rid'].split('_')[0][:4]]+=1
    json.dump(J,open(R+f'E-0191/specs/bHF_{k}.json','w'))
print(c,sum(n.values()),n.most_common(6))
