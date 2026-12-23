"""score193a.py: step 3a, forced close (plan.md)"""
import json, subprocess, sys, numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');P=[];A=['NOSW','BULK'];X={}
for a in A:
    R=[json.loads(l) for l in open(f'{E}/out/fc{a}.jsonl')];assert len(R)==63
    for t in ('math','zebra'):
        fn=f'{E}/res/rows_fc{a}_{t}.jsonl';h=open(fn,'w')
        for r in R:
            X[a,r['rid']]=r
            if r['meta']['task']==t: h.write(json.dumps(dict(model='hybrid',bench=t,task=t,arm=a,seed=r['seed'],id=r['rid'],idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=len(r['prompt_ids']),n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
        h.close();P.append(subprocess.Popen([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task',t,'--out',f'{E}/res/pu_fc{a}_{t}.jsonl'],stdout=subprocess.DEVNULL))
assert all(p.wait()==0 for p in P)
rd=lambda n:{u['id']:100*float(u['value']) for t in('math','zebra') for u in map(json.loads,open(f'{E}/res/pu_{n}_{t}.jsonl'))}
F={a:rd('fc'+a) for a in A};N={a:rd(a) for a in A};K=sorted(F['NOSW']);G=[X['NOSW',k]['group'] for k in K];tk=[X['NOSW',k]['meta']['task'] for k in K]
def ci(d,g):
    u=sorted(set(g));s=np.array([sum(x for x,y in zip(d,g) if y==z) for z in u]);n=np.array([g.count(z) for z in u]);j=np.random.default_rng(0).integers(0,len(u),(10000,len(u)));b=s[j].sum(1)/n[j].sum(1);return [round(float(v),1) for v in (np.mean(d),*np.percentile(b,(2.5,97.5)))]
for t in ('all','math','zebra'):
    I=[i for i in range(len(K)) if t in('all',tk[i])];g=[G[i] for i in I];v=lambda S:np.array([S[K[i]] for i in I])
    print(t,len(I),'forced right:',{a:round(v(F[a]).mean(),1) for a in A},'natural right:',{a:round(v(N[a]).mean(),1) for a in A},'answer unfinished:',{a:round(100*np.mean([not X[a,K[i]]['stopped'] for i in I]),1) for a in A});print('   forced NOSW - BULK',ci(v(F['NOSW'])-v(F['BULK']),g),'| BULK forced - natural',ci(v(F['BULK'])-v(N['BULK']),g),'| NOSW forced - natural',ci(v(F['NOSW'])-v(N['NOSW']),g))
json.dump({a:F[a] for a in A},open(f'{E}/res/step3a.json','w'))
