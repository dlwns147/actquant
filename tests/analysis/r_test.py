# REGISTERED 11-22 00:4x: retrieval objective R = sum over far reads Phi(-m0 / sqrt(2 s_lh^2)); FP16 margin histogram x config score-noise variance per head
import os,sys,json,glob,csv,numpy as np
from scipy.stats import norm, spearmanr
exec(open('tests/analysis/heldout_E.py').read().split("for m,KN,kf in")[0])
exec(open('tests/analysis/hlen_an.py').read().split('for m,KN,kf,Ls in')[0].replace("os.chdir","pass; os.chdir"))
def Rval(x,H):
    LG=x['LG']; nl=len(LG[0]); tot=0.0; n=0.0
    for l in range(nl):
        if H[l] is None: continue
        hs=np.array(H[l],dtype=float); s2=np.zeros(hs.shape[0]); c=np.zeros(hs.shape[0])
        for d in LG:
            if d[l] is None: continue
            a=np.array(d[l]); s2+=a[0]; c+=a[5]
        s=np.sqrt(2*s2/np.maximum(c,1))+1e-9; centers=(np.arange(96)+0.5)*0.125
        tot+=float((hs*norm.cdf(-centers[None,:]/s[:,None])).sum()); n+=hs.sum()
    return tot/max(n,1)
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    hf=glob.glob(f'save/awq_table/2611220040_m0hist/{m}/L32768/shard*.jsonl')
    if not hf: print(m,'no histogram yet'); continue
    H=json.loads(open(hf[0]).readline())['M0H']
    R2=rd(f'save/awq_table/2611201330_plen2/{m}/L32768/shard*.jsonl'); R3=rd(f'save/awq_table/2611201500_plen3/{m}/L32768/shard*.jsonl')
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; S0=list(csv.DictReader(open(OD+'/archs.csv')))
    # Test 1: mechanism over the 10 budgets
    dR=[];dm=[]
    for i in range(10):
        b=S0[i]['budget']; dR.append(Rval(R2[f'S0:{b}'],H)-Rval(R2[f'knap:{b}'],H))
        r=diff(load(OD,'m_helmet50_32768_a100',i,32768),load(KD,'m_helmet50_32768_a100',kf(i),32768)); dm.append(r[1])
    print(f'== {m}: Test 1 Spearman((S0 - knap) R, (ours - knap) HELMET 32K macro) {spearmanr(dR,dm)[0]:+.2f} (need < 0); dR '+' '.join(f'{v:+.4f}' for v in dR))
    # Test 2: held-out HELMET 32K pair-families containing a rank-2 config (heldout_E pairing), R vs J at 32K
    PD=f'save/awq_table/2611130100_{m}_{T}_top5'; P5=list(csv.DictReader(open(PD+'/archs.csv'))); C=[]
    for i in range(10):
        b=S0[i]['budget']
        for D,ix,rid,src in [(OD,i,f'S0:{b}',R2),(KD,kf(i),f'knap:{b}',R2)]+[(PD,int(r['idx']),'top5:'+r['who'],R3) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]:
            if rid not in src: continue
            X=globals()['load'](D,'m_helmet50_32768_a100',ix,32768)
            if not X or len(X)<10: continue
            C.append(dict(b=b,X=X,J=float(np.log(np.mean(src[rid]['J']))),R=Rval(src[rid],H),held=rid.startswith('top5')))
    CL=[]
    for b in sorted({c['b'] for c in C},key=float):
        cs=[c for c in C if c['b']==b]
        for x in range(len(cs)):
            for y in range(x+1,len(cs)):
                a,c=cs[x],cs[y]
                if not (a['held'] or c['held']): continue
                for f,ts in FAM.items():
                    Pp=[np.array([a['X'][t][k]-c['X'][t][k] for k in sorted(set(a['X'][t])&set(c['X'][t]))]) for t in ts]
                    e=np.mean([p.mean() for p in Pp]); bs=[np.mean([p[rg.integers(len(p),size=len(p))].mean() for p in Pp]) for _ in range(1000)]
                    lo,hi=np.percentile(bs,[2.5,97.5])
                    if lo>0 or hi<0: CL.append(dict(b=b,f=f,d=e,r={'J':a['J']-c['J'],'R':a['R']-c['R']}))
    ok=lambda k:np.array([.5 if c['r'][k]==0 else float((c['r'][k]<0)==(c['d']>0)) for c in CL]); A={k:ok(k) for k in 'JR'}; Bc=np.array([c['b'] for c in CL])
    out=[]
    for _ in range(4000):
        ix=np.concatenate([rg.choice(np.where(Bc==b)[0],size=(Bc==b).sum()) for b in np.unique(Bc)]); out.append(A['R'][ix].mean()-A['J'][ix].mean())
    lo,hi=np.percentile(out,[2.5,97.5]); thr=0 if m.startswith('Qwen') else -0.05
    fm={f:((np.array([c['f']==f for c in CL])).sum(),A['J'][[c['f']==f for c in CL]].mean(),A['R'][[c['f']==f for c in CL]].mean()) for f in FAM if any(c['f']==f for c in CL)}
    harm=[f for f,(n,j,z) in fm.items() if j>=.75 and z<j-.10]
    print(f"   Test 2: {len(C)} configs, {len(CL)} held-out pair-families: share J {A['J'].mean():.3f}  R {A['R'].mean():.3f}  R-J [{lo:+.3f}, {hi:+.3f}] (need > {thr})  harmed {harm} -> {'PASS' if lo>thr and not harm else 'FAIL'}")
    for f,(n,j,z) in fm.items(): print(f'     {f:8s} n {n:3d}  J {j:.2f}  R {z:.2f}')
