# REGISTERED 11-20 15:0x / 15:1x: held-out test of decisive-row erosion E at 32K vs J at 32K on HELMET 32K within-budget clear pair-families.
# Arms: J (ln J), C_E = z(ln J) + z(E) (z over the model's configs), LEX = J unless |d ln J| < J noise, then E (primary, 15:1x).
import os,json,csv,glob,sys,numpy as np
os.chdir('/home1/leesangjun/SJ/actquant/search'); T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rg=np.random.default_rng(0)
FAM={'Recall':['json_kv'],'RAG':['kilt_nq','kilt_triviaqa','kilt_hotpotqa','kilt_popqa'],'Re-rank':['msmarco_rerank_psg'],'ICL':['icl_trec_coarse','icl_trec_fine','icl_banking77','icl_clinic150']}
NOISE={'Qwen3-8B':0.011,'Llama-3.1-8B-Instruct':0.007}
def load(D,idx):
    o={}
    for ts in FAM.values():
        for t in ts:
            f=f'{D}/m_helmet50_32768_a100/helmet_{idx}_len32768/{t}.jsonl'
            if not os.path.exists(f): continue
            R=[json.loads(l) for l in open(f)]
            if R and all('score' in x for x in R): o[t]={x['input_sha256']:100*float(x['score'])/(100 if t=='msmarco_rerank_psg' and float(x['score'])>1 else 1) for x in R}
    return o
def rd(pat):
    o={}
    for f in glob.glob(pat):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
def E(x):
    nl=len(x['LG'][0]); a=b=0.0
    for d in x['LG']:
        for l in range(0,2*nl//3):
            if d[l] is None: continue
            s=np.array(d[l]); a+=s[7].sum(); b+=s[8].sum()
    return a/max(b,1e-9)
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    R2=rd(f'save/awq_table/2611201330_plen2/{m}/L32768/shard*.jsonl'); R3=rd(f'save/awq_table/2611201500_plen3/{m}/L32768/shard*.jsonl')
    if not R3: print(m,'no held-out readings yet'); continue
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=f'save/awq_table/2611130100_{m}_{T}_top5'
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    C=[]
    for i in range(10):
        b=S0[i]['budget']
        for D,ix,rid,src in [(OD,i,f'S0:{b}',R2),(KD,kf(i),f'knap:{b}',R2)]+[(PD,int(r['idx']),'top5:'+r['who'],R3) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]:
            if rid not in src: continue
            X=load(D,ix)
            if len(X)<10: continue
            C.append(dict(b=b,id=rid,J=float(np.log(np.mean(src[rid]['J']))),E=E(src[rid]),X=X,held=rid.startswith('top5')))
    zJ=np.std([c['J'] for c in C]); zE=np.std([c['E'] for c in C]); mJ=np.mean([c['J'] for c in C]); mE=np.mean([c['E'] for c in C])
    for c in C: c['C']=(c['J']-mJ)/zJ+(c['E']-mE)/zE
    CL=[]
    for b in sorted({c['b'] for c in C},key=float):
        R=[c for c in C if c['b']==b]
        for x in range(len(R)):
            for y in range(x+1,len(R)):
                a,c=R[x],R[y]
                if not (a['held'] or c['held']): continue   # held-out: every pair contains a config E never read before
                for f,ts in FAM.items():
                    P=[np.array([a['X'][t][k]-c['X'][t][k] for k in sorted(set(a['X'][t])&set(c['X'][t]))]) for t in ts]
                    e=np.mean([p.mean() for p in P]); bs=[np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in P]) for _ in range(1000)]
                    lo,hi=np.percentile(bs,[2.5,97.5])
                    if lo>0 or hi<0:
                        dJ=a['J']-c['J']; lex=dJ if abs(dJ)>=NOISE[m] else a['E']-c['E']
                        CL.append(dict(b=b,f=f,d=e,r={'J':dJ,'C':a['C']-c['C'],'LEX':lex,'E':a['E']-c['E']}))
    ok=lambda k:np.array([.5 if c['r'][k]==0 else float((c['r'][k]<0)==(c['d']>0)) for c in CL])
    A={k:ok(k) for k in ('J','C','LEX','E')}; Bc=np.array([c['b'] for c in CL]); thr=0 if m.startswith('Qwen') else -0.05
    print(f'== {m}: {len(C)} configs, {len(CL)} held-out clear pair-families')
    for k in ('E',):
        out=[]
        for _ in range(4000):
            ix=np.concatenate([rg.choice(np.where(Bc==b)[0],size=(Bc==b).sum()) for b in np.unique(Bc)]); out.append(A[k][ix].mean()-A['J'][ix].mean())
        lo,hi=np.percentile(out,[2.5,97.5])
        fam={f:((np.array([c['f']==f for c in CL])).sum(),A['J'][[c['f']==f for c in CL]].mean(),A[k][[c['f']==f for c in CL]].mean()) for f in FAM if any(c['f']==f for c in CL)}
        harm=[f for f,(n,j,z) in fam.items() if j>=.75 and z<j-.10]
        print(f"  {k:3s}{' (primary)' if k=='LEX' else ''}: share J {A['J'].mean():.3f}  {k} {A[k].mean():.3f}  diff [{lo:+.3f}, {hi:+.3f}] (need lower > {thr})  harmed {harm} -> {'PASS' if lo>thr and not harm else 'FAIL'}")
        for f,(n,j,z) in fam.items(): print(f'     {f:8s} n {n:3d}  J {j:.2f}  {k} {z:.2f}')
