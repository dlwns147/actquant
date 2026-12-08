# REGISTERED 11-21 10:0x: approach 1 - price configs with the axis-alone HELMET 32K map (D) vs J at 32K, held-out frontier pairs (HELMET 32K)
import os,sys,json,csv,glob,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
def load(D,idx,sub):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/{sub}/helmet_{idx}_len32768/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def cells(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th={'E':range(0,L//3),'M':range(L//3,2*L//3),'L':range(2*L//3,L)}; o={}
    for t,ls in th.items():
        ls=list(ls)
        o[f'qk2_{t}']=(16-np.mean([w[k][l] for k in ('self_attn.q_proj','self_attn.k_proj') for l in ls]))/14
        o[f'vo2_{t}']=(16-np.mean([w[k][l] for k in ('self_attn.v_proj','self_attn.o_proj') for l in ls]))/14
        o[f'mlp2_{t}']=(16-np.mean([w[k][l] for k in ('mlp.gate_proj','mlp.up_proj','mlp.down_proj') for l in ls]))/14
        o[f'kc2_{t}']=(16-np.mean([a['q']['k'][l][0] for l in ls]))/14; o[f'vc2_{t}']=(16-np.mean([a['q']['v'][l][0] for l in ls]))/14
        o[f'kp64_{t}']=np.mean([a['p']['k'][l] for l in ls])/64; o[f'vp64_{t}']=np.mean([a['p']['v'][l] for l in ls])/64
    return o
def fam(x): return {f:np.mean([np.mean(list(x[t].values())) for t in ts]) for f,ts in FAM.items() if all(t in x for t in ts)}
def rd(pat):
    o={}
    for f in glob.glob(pat):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    AD=f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA=list(csv.DictReader(open(AD+'/archs.csv'))); F=fam(load(AD,0,'m_helmet50_32768_h200'))
    DMG={r['who']:np.mean([F[f]-v for f,v in fam(load(AD,int(r['idx']),'m_helmet50_32768_h200')).items()]) for r in AA[1:]}
    R=rd(f'save/awq_table/2611201330_plen2/{m}/L32768/shard*.jsonl')|rd(f'save/awq_table/2611201500_plen3/{m}/L32768/shard*.jsonl')
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=f'save/awq_table/2611130100_{m}_{T}_top5'
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); K=list(csv.DictReader(open(KD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    C=[]
    for i in range(10):
        b=S0[i]['budget']
        for D,ix,aj,rid in [(OD,i,S0[i]['arch_json'],f'S0:{b}'),(KD,kf(i),K[kf(i)]['arch_json'],f'knap:{b}')]+[(PD,int(r['idx']),r['arch_json'],'top5:'+r['who']) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]:
            X=load(D,ix,'m_helmet50_32768_a100')
            if len(X)<10 or rid not in R: continue
            c=cells(json.loads(aj)); C.append(dict(b=b,X=X,J=float(np.log(np.mean(R[rid]['J']))),D=sum(DMG[k]*c[k] for k in DMG)))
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
                    if lo>0 or hi<0: CL.append(dict(b=b,f=f,d=e,r={'J':a['J']-c['J'],'D':a['D']-c['D']}))
    ok=lambda k:np.array([.5 if c['r'][k]==0 else float((c['r'][k]<0)==(c['d']>0)) for c in CL]); A={k:ok(k) for k in 'JD'}; Bc=np.array([c['b'] for c in CL])
    out=[]
    for _ in range(4000):
        ix=np.concatenate([rg.choice(np.where(Bc==b)[0],size=(Bc==b).sum()) for b in np.unique(Bc)]); out.append(A['D'][ix].mean()-A['J'][ix].mean())
    lo,hi=np.percentile(out,[2.5,97.5]); thr=0 if m.startswith('Qwen') else -0.05
    fm={f:((np.array([c['f']==f for c in CL])).sum(),A['J'][[c['f']==f for c in CL]].mean(),A['D'][[c['f']==f for c in CL]].mean()) for f in FAM if any(c['f']==f for c in CL)}
    harm=[f for f,(n,j,z) in fm.items() if j>=.75 and z<j-.10]
    print(f"== {m}: {len(C)} configs, {len(CL)} clear pair-families: share J {A['J'].mean():.3f}  D {A['D'].mean():.3f}  D-J [{lo:+.3f}, {hi:+.3f}] (need > {thr})  harmed {harm} -> {'PASS' if lo>thr and not harm else 'FAIL'}")
    for f,(n,j,z) in fm.items(): print(f'     {f:8s} n {n:3d}  J {j:.2f}  D {z:.2f}')
