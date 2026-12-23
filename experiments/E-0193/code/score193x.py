"""score193x.py: step 3a as amended after p3: forced close at 14,336, cut answers continued to the original limit (fx*). Per task: control and lost texts"""
import json, os, subprocess, sys, numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');A=['NOSW','BULK'];X={};P=[]
J=lambda f:[json.loads(l) for l in open(f)]
for a in A:
    for k in('fc','fd'): X.update({(a,r['rid']):r for r in J(f'{E}/out/{k}{a}.jsonl')})
    cut={r for (b,r),v in X.items() if b==a and not v['stopped']};x={r['rid']:r for r in J(f'{E}/out/fx{a}.jsonl')};assert set(x)==cut,(len(x),len(cut));X.update({(a,k):v for k,v in x.items()})
    for t in('math','zebra'):
        fn=f'{E}/res/rows_fx{a}_{t}.jsonl';h=open(fn,'w')
        for (b,i),r in X.items():
            if b==a and r['meta']['task']==t: h.write(json.dumps(dict(model='hybrid',bench=t,task=t,arm=a,seed=r['seed'],id=i,idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=len(r['prompt_ids']),n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
        h.close();P.append(subprocess.Popen([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task',t,'--out',f'{E}/res/pu_fx{a}_{t}.jsonl'],stdout=subprocess.DEVNULL))
assert all(p.wait()==0 for p in P)
rd=lambda n:{u['id']:float(u['value'])>0 for t in('math','zebra') for u in J(f'{E}/res/pu_{n}_{t}.jsonl')}
F={a:rd('fx'+a) for a in A};N={a:rd(a) for a in A};full={a:{r['rid']:r for r in J(f'{E}/out/fork_{a}.jsonl')} for a in A};tk={i:r['meta']['task'] for i,r in full['NOSW'].items()}
f=lambda a,I:f"{sum(F[a][i] for i in I)}/{len(I)} (not finished {sum(not X[a,i]['stopped'] for i in I)})"
for t in('math','zebra'):
    U=[i for i in tk if tk[i]==t];b=[i for i in U if i in F['BULK']];n=[i for i in U if i in F['NOSW']];both=[i for i in b if i in F['NOSW']]
    L=[i for i in U if N['NOSW'][i] and not full['BULK'][i]['stopped']];LB=[i for i in L if i in F['BULK']];C=[i for i in both if N['NOSW'][i]];CL=[i for i in C if i in L]
    print(f'== {t}: texts {len(U)}, open at the forced close NOSW {len(n)} BULK {len(b)} both {len(both)}');print('  all forced: NOSW',f('NOSW',n),'BULK',f('BULK',b));print('  open in both: NOSW',f('NOSW',both),'BULK',f('BULK',both))
    print(f'  LOST = right without narrowing, unfinished with it: {len(L)}, open at close in BULK {len(LB)}: BULK forced right',f('BULK',LB));print('  CONTROL = open in both, right naturally without narrowing: NOSW forced',f('NOSW',C),'| BULK forced',f('BULK',C),'| of them LOST: NOSW',f('NOSW',CL),'BULK',f('BULK',CL))
    print('  never end in either:',(lambda I:f('NOSW',I)+' | BULK '+f('BULK',I))([i for i in both if not full['NOSW'][i]['stopped'] and not full['BULK'][i]['stopped']]))
