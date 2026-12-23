"""score193s.py: step 6. sGAIN, sPAIR, sPFWD against BULK, FWD, NOSW on the 121 forked texts; also right on all 634 (as step 1: texts ended before the switch keep their score) is left to score193.py"""
import json, subprocess, sys, numpy as np
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';E=f'{B}/E-0193';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16');N=['sGAIN','sPAIR','sPFWD'];P=[];J=lambda f:[json.loads(l) for l in open(f)];S={x['rid']:x for x in json.load(open(f'{E}/specs/fork.json'))['rows']};R={}
for a in N+['NOSW','BULK','FWD']:
    X=J(f"{E}/out/{a if a in N else 'fork_'+a}.jsonl");assert len(X)==121 and all(r['gen'][:S[r['rid']]['t_b']]==S[r['rid']]['hist'] for r in X);R[a]={r['rid']:r for r in X}
    for t in('math','zebra') if a in N else ():
        fn=f'{E}/res/rows_{a}_{t}.jsonl';h=open(fn,'w')
        for r in X:
            if r['meta']['task']==t: h.write(json.dumps(dict(model='hybrid',bench=t,task=t,arm=a,seed=r['seed'],id=r['rid'],idx=r['meta']['idx'],gold=r['meta']['gold'],gen_ids=r['gen'],hit_cap=not r['stopped'],prompt_len=len(r['prompt_ids']),n_tokens=len(r['gen']),n_gen=len(r['gen']),text=T.decode(r['gen'],skip_special_tokens=False)))+'\n')
        h.close();P.append(subprocess.Popen([sys.executable,f'{B}/E-0169/p3/score169.py',fn,'--task',t,'--out',f'{E}/res/pu_{a}_{t}.jsonl'],stdout=subprocess.DEVNULL))
assert all(p.wait()==0 for p in P);V={a:{u['id']:100.*(float(u['value'])>0) for t in('math','zebra') for u in J(f'{E}/res/pu_{a}_{t}.jsonl')} for a in R};K=sorted(S);tk=np.array([S[k]['meta']['task'] for k in K]);G=np.array([f"{S[k]['meta']['task']}{S[k]['meta']['idx']}" for k in K]);g3=lambda x:{tuple(x[i:i+8]) for i in range(len(x)-7)}
def ci(d,g):
    u,i=np.unique(g,return_inverse=True);s=np.bincount(i,d);n=np.bincount(i);j=np.random.default_rng(0).integers(0,len(u),(10000,len(u)));return [round(float(v),1) for v in (d.mean(),*np.percentile(s[j].sum(1)/n[j].sum(1),(2.5,97.5)))]
def redo(r):
    h=S[r['rid']]['hist'];o=g3(h);x=r['gen'][len(h):len(h)+2048];return 100*np.mean([tuple(x[i:i+8]) in o for i in range(len(x)-7)]) if len(x)>8 else np.nan
W={a:np.array([redo(R[a][k]) for k in K]) for a in R}
for t in('all','math','zebra'):
    m=(tk==t)|(t=='all');v=lambda a:np.array([V[a][k] for k in K])[m];c=lambda a:np.array([100.*(not R[a][k]['stopped']) for k in K])[m];print(f'== {t} {m.sum()}: right',{a:round(v(a).mean(),1) for a in R},'| unfinished',{a:round(c(a).mean(),1) for a in R},'| old text again',{a:round(float(np.nanmean(W[a][m])),1) for a in R})
    for a,b in(('NOSW','BULK'),('sGAIN','BULK'),('sPAIR','BULK'),('sPAIR','sGAIN'),('NOSW','sPAIR'),('NOSW','sGAIN'),('sPFWD','FWD'),('sPFWD','BULK'),('NOSW','sPFWD')): print('  ',a,'-',b,ci(v(a)-v(b),G[m]))
