# REGISTERED 11-21 10:2x: noise-power map D_n on the held-out 16K top-5 pools (HELMET 16K, 4 families) vs J (4K logitP)
import os,sys,json,csv,glob,numpy as np
exec(open('tests/analysis/approach1.py').read().split("for m,KN,kf in")[0])
HFAM=FAM
def cells_n(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th={'E':range(0,L//3),'M':range(L//3,2*L//3),'L':range(2*L//3,L)}; o={}; n=lambda b:4.0**(2-b)
    for t,ls in th.items():
        ls=list(ls)
        o[f'qk2_{t}']=np.mean([n(w[k][l]) for k in ('self_attn.q_proj','self_attn.k_proj') for l in ls])
        o[f'vo2_{t}']=np.mean([n(w[k][l]) for k in ('self_attn.v_proj','self_attn.o_proj') for l in ls])
        o[f'mlp2_{t}']=np.mean([n(w[k][l]) for k in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj') for l in ls])
        o[f'kc2_{t}']=np.mean([n(a['q']['k'][l][0]) for l in ls]); o[f'vc2_{t}']=np.mean([n(a['q']['v'][l][0]) for l in ls])
        o[f'kp64_{t}']=np.mean([a['p']['k'][l] for l in ls])/64; o[f'vp64_{t}']=np.mean([a['p']['v'][l] for l in ls])/64
    return o
def load16(D,idx):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/m_helmet50_a100/helmet_{idx}_len16384/{t}.jsonl' if not os.environ.get('LBFAM') else f'{D}/m_lb16k_a100/longbench_{idx}/pred/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:(100*float(x['score']) if not os.environ.get('LBFAM') else float(x['score']))/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
for m in [x for x in ['Qwen3-8B','Llama-3.1-8B-Instruct'] if os.environ.get('ONLY','') in x]:
    AD=f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA=list(csv.DictReader(open(AD+'/archs.csv'))); F=fam(load(AD,0,'m_helmet50_32768_h200'))
    if os.environ.get('LBMAP'):   # 11-21 registered family map: LongBench-built axis-alone damages (8 tasks, 16K)
        LBF={'Single-doc QA':['qasper'],'Few-shot':['trec','triviaqa','samsum'],'Summarization':['qmsum','multi_news'],'Code':['lcc','repobench-p']}
        md='m_lb16k_h200' if m.startswith('Qwen') else 'm_lb16k_pro'
        def lbl(i):
            o={}
            for ts in LBF.values():
                for tt in ts:
                    f=f'{AD}/{md}/longbench_{i}/pred/{tt}.jsonl'
                    if os.path.exists(f): o[tt]={x['input_sha256']:float(x['score']) for x in map(json.loads,open(f))}
            return o
        fl=lambda x:{f:np.mean([np.mean(list(x[tt].values())) for tt in ts]) for f,ts in LBF.items() if all(tt in x for tt in ts)}
        F=fl(lbl(0)); assert len(F)==4, 'LongBench map incomplete'
        DMG={r['who']:np.mean([F[f]-v for f,v in fl(lbl(int(r['idx']))).items()]) for r in AA[1:]}
    else:
        globals()['FAM']=HFAM; F=fam(load(AD,0,'m_helmet50_32768_h200'))
        DMG={r['who']:np.mean([F[f]-v for f,v in fam(load(AD,int(r['idx']),'m_helmet50_32768_h200')).items()]) for r in AA[1:]}
    if os.environ.get('LBFAM'): globals()['FAM']={'Single-doc QA':['qasper'],'Few-shot':['trec','triviaqa','samsum'],'Summarization':['qmsum','multi_news'],'Code':['lcc','repobench-p']}
    LP=rd(f'save/awq_table/2611130200_logitP/{m}/shard*.jsonl')
    PD=f'save/awq_table/2611130100_{m}_{T}_top5'; P5=list(csv.DictReader(open(PD+'/archs.csv'))); C=[]
    for r in P5:
        rid='top5:'+r['who']
        if rid not in LP: continue
        X=load16(PD,int(r['idx']))
        if len(X)<sum(len(v) for v in FAM.values()): continue
        c=cells_n(json.loads(r['arch_json'])); C.append(dict(b=r['budget'],X=X,J=float(np.mean(np.log(np.clip(LP[rid]['J'],1e-6,None)))),D=sum(DMG[k]*c[k] for k in DMG),kn='knap' in r['who']))
    CL=[]
    for b in sorted({c['b'] for c in C},key=float):
        cs=[c for c in C if c['b']==b]
        for x in range(len(cs)):
            for y in range(x+1,len(cs)):
                a,c=cs[x],cs[y]
                for f,ts in FAM.items():
                    P=[np.array([a['X'][t][k]-c['X'][t][k] for k in sorted(set(a['X'][t])&set(c['X'][t]))]) for t in ts]
                    e=np.mean([p.mean() for p in P]); bs=[np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in P]) for _ in range(1000)]
                    lo,hi=np.percentile(bs,[2.5,97.5])
                    if lo>0 or hi<0: CL.append(dict(b=b,f=f,d=e,kn=a['kn']!=c['kn'],r={'J':a['J']-c['J'],'D':a['D']-c['D']}))
    ok=lambda k:np.array([.5 if c['r'][k]==0 else float((c['r'][k]<0)==(c['d']>0)) for c in CL]); A={k:ok(k) for k in 'JD'}; Bc=np.array([c['b'] for c in CL]); KN=np.array([c['kn'] for c in CL])
    out=[]
    for _ in range(4000):
        ix=np.concatenate([rg.choice(np.where(Bc==b)[0],size=(Bc==b).sum()) for b in np.unique(Bc)]); out.append(A['D'][ix].mean()-A['J'][ix].mean())
    lo,hi=np.percentile(out,[2.5,97.5]); thr=0 if m.startswith('Qwen') else -0.05
    fm={f:((np.array([c['f']==f for c in CL])).sum(),A['J'][[c['f']==f for c in CL]].mean(),A['D'][[c['f']==f for c in CL]].mean()) for f in FAM if any(c['f']==f for c in CL)}
    harm=[f for f,(n,j,z) in fm.items() if j>=.75 and z<j-.10]
    print(f"== {m}: {len(C)} pool configs, {len(CL)} clear pair-families: share J {A['J'].mean():.3f}  D_n {A['D'].mean():.3f}  D_n-J [{lo:+.3f}, {hi:+.3f}] (need > {thr})  harmed {harm} -> {'PASS' if lo>thr and not harm else 'FAIL'}; within ours: J {A['J'][~KN].mean():.2f} D_n {A['D'][~KN].mean():.2f} (n {(~KN).sum()}), ours-vs-knap: J {A['J'][KN].mean():.2f} D_n {A['D'][KN].mean():.2f} (n {KN.sum()})")
    for f,(n,j,z) in fm.items(): print(f'     {f:8s} n {n:3d}  J {j:.2f}  D_n {z:.2f}')
