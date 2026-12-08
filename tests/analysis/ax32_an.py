# REGISTERED 11-21 01:0x: axis-alone prices at 32K vs the HELMET 32K frontier price (h32map features: attn E/M/L, mlp E/M/L, K bits, V bits, K kept, V kept).
# Reading price per feature unit p_r(f) = -(reading change) / (feature change) of the axis-alone config; summed over the cells that map to each feature.
import json,glob,sys,numpy as np
exec(open('tests/analysis/h32map.py').read().split("for m,KN,kf in")[0])
def rd(pat):
    o={}
    for f in glob.glob(pat):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
def stats(x,rows):
    nl=len(x['LG'][0]); out={}
    for nm,(num,den,lay) in rows.items():
        a=b=0.0
        for d in x['LG']:
            for l in lay(nl):
                if d[l] is None: continue
                s=np.array(d[l]); a+=s[num].sum(); b+=s[den].sum()
        out[nm]=a/max(b,1e-9)
    out['J']=float(np.mean(x['J'])); return out
ROWS={'Edec':(7,8,lambda n:range(0,2*n//3)),'Fdec':(6,8,lambda n:range(n)),'noise':(0,5,lambda n:range(n)),'Fexp':(9,5,lambda n:range(n))}
CELL2F={'qk':('attn',0.5),'vo':('attn',0.5),'mlp':('mlp',1.0)}   # qk / vo move the 4-projection attention mean by half of their bit change
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    R=rd(f'save/awq_table/2611210100_axis32/{m}/L32768/shard*.jsonl')
    if len(R)<22: print(m,'incomplete',len(R)); continue
    S={i:stats(x,ROWS) for i,x in R.items()}; F=S['FP16']
    readings=['J','noise','Fdec','Edec']+(['Fexp'] if all(len(np.array(R['FP16']['LG'][0][0]))>9 for _ in [0]) else [])
    P={r:np.zeros(len(FN)) for r in readings}
    for t_i,t in enumerate('EML'):
        for ax,(part,frac) in CELL2F.items():
            j=FN.index(f'{part}{t}'); dfeat=-14*frac   # third T 16 -> 2 bits: that third's mean bits fall by 14 * frac
            for r in readings: P[r][j]+=-(S[f'{ax}2_{t}'][r]-F[r])/dfeat
        for ax,fname,df in [('kc2','Kbit',-14/3),('vc2','Vbit',-14/3),('kp64','Kprune',64/3),('vp64','Vprune',64/3)]:
            j=FN.index(fname)
            for r in readings: P[r][j]+=-(S[f'{ax}_{t}'][r]-F[r])/df
    # HELMET 32K raw price per feature unit (ridge on standardized differences, then / sd), same pairs as h32map
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=glob.glob(f'save/awq_table/2611130100_{m}_{T}_top5')[0]
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); K=list(csv.DictReader(open(KD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    C=[]
    for i in range(10):
        b=S0[i]['budget']
        for D,ix,aj in [(OD,i,S0[i]['arch_json']),(KD,kf(i),K[kf(i)]['arch_json'])]+[(PD,int(r['idx']),r['arch_json']) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]:
            X=load(D,ix,32768)
            if len(X)==10: C.append(dict(b=b,x=feats(json.loads(aj)),X=X))
    PR=[]
    for b in sorted({c['b'] for c in C},key=float):
        cs=[c for c in C if c['b']==b]
        for i in range(len(cs)):
            for k in range(i+1,len(cs)):
                d=fam(cs[i]['X'],cs[k]['X'])
                if d: PR.append((b,cs[i]['x']-cs[k]['x'],np.mean(list(d.values()))))
    DX=np.array([p[1] for p in PR]); sd=DX.std(0)+1e-9; y=np.array([p[2] for p in PR]); Bp=np.array([p[0] for p in PR]); B=sorted(set(Bp))
    fit=lambda ix: np.linalg.solve((DX[ix]/sd).T@(DX[ix]/sd)+10*np.eye(len(FN)),(DX[ix]/sd).T@y[ix])/sd
    H=fit(np.arange(len(PR))); BS=[fit(np.concatenate([np.where(Bp==b)[0] for b in rg.choice(B,len(B))])) for _ in range(300)]
    # compare in standardized units (price x frontier sd), so every feature counts on the scale it actually varies at the frontier
    cos=lambda a,b:float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
    print(f'== {m}: axis-alone prices (x frontier sd, normalized) vs HELMET 32K frontier price')
    print(f"{'':10s}"+' '.join(f'{n:>7s}' for n in FN))
    print(f"{'HELMET32K':10s}"+' '.join(f'{v:+7.2f}' for v in (H*sd)/np.abs(H*sd).max()))
    for r in readings:
        v=P[r]*sd; cb=[cos(v,h*sd) for h in BS]
        print(f"{r:10s}"+' '.join(f'{u:+7.2f}' for u in v/np.abs(v).max())+f"   cos {cos(v,H*sd):+.2f} [{np.percentile(cb,2.5):+.2f}, {np.percentile(cb,97.5):+.2f}]")
