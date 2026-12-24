"""readF1.py: step 40, why F1 loses puzzles. (1) widths per layer of the plans; (2) ZebraLogic items F1 gets wrong and HX1017 right: did it finish, does the thinking hold the solution, what is wrong in the written answer (rows, format), by size"""
import json,numpy as np,torch,re,collections
R='/SSD/actquant_rloop/';PW=dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',F0='E-0194/F0.pt',F1='E-0194/F1.pt')
B={n:(lambda p:np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']) for n,f in PW.items()}
print('2-bit heads per layer');[print(n,(b==2).sum(1).tolist()) for n,b in B.items()];print('bits per layer');[print(n,b.sum(1).tolist()) for n,b in B.items()]
d=lambda f:{w['id']:w for w in map(json.loads,open(f))}
f=d(R+'E-0194/b/results/rows_F1_zebra.jsonl');h=d(R+'E-0190/results/s2/rows_RSR_zebra.jsonl');pf=d(R+'E-0194/b/results/pu_F1_zebra.jsonl') if 'id' in json.loads(open(R+'E-0194/b/results/pu_F1_zebra.jsonl').readline()) else None
w=next(iter(f.values()));print({k:(str(v)[:80]) for k,v in w.items()});print('pu',open(R+'E-0194/b/results/pu_F1_zebra.jsonl').readline()[:600])
