# REGISTERED 11-21 20:4x: local prices from the memory-neutral moves around S0 (8 families) predict (D_n pick - S0) at the same budgets, vs the 2-bit map
import glob,csv,sys,json,numpy as np
exec(open('tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
load8,FAM8=load,FAM
exec(open('tests/analysis/approach1n.py').read().split("for m in [x for x")[0])
def feats(a):
    w=a['q']['w']; L=len(w['mlp.up_proj']); th=[range(0,L//3),range(L//3,2*L//3),range(2*L//3,L)]
    att=np.mean([w[k] for k in w if 'self_attn' in k],0); mlp=np.mean([w[k] for k in w if 'mlp' in k],0)
    return np.array([att[list(t)].mean() for t in th]+[mlp[list(t)].mean() for t in th])
for m,KN in [('Qwen3-8B','qwen'),('Llama-3.1-8B-Instruct','llama')]:
    S0P=f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep'; PS=f'save/awq_table/2611182100_{m}_{TAG}_sens'; DD=f'save/awq_table/2611211600_{m}_{TAG}_dnpick'
    R=list(csv.DictReader(open(PS+'/archs.csv'))); S0=list(csv.DictReader(open(S0P+'/archs.csv'))); DP=list(csv.DictReader(open(DD+'/archs.csv')))
    globals()['FAM']=FAM8; X=[];Y=[]
    for r in R:
        si=int(r['s0_idx']); s0=load8(S0P,H,L,si); x=load8(PS,H,L,int(r['idx'])); P=per(x,s0)
        if len(P)<8: continue
        X.append(feats(json.loads(r['arch_json']))-feats(json.loads(S0[si]['arch_json']))); Y.append(mac(P))
    X=np.array(X); Y=np.array(Y); sd=X.std(0)+1e-9
    w=np.linalg.solve((X/sd).T@(X/sd)+1.0*np.eye(X.shape[1]),(X/sd).T@Y)/sd
    print(f'== {m}: {len(Y)} moves; local price (points per +1 mean bit) attn E/M/L {w[0]:+.1f} {w[1]:+.1f} {w[2]:+.1f} | mlp E/M/L {w[3]:+.1f} {w[4]:+.1f} {w[5]:+.1f}')
    AD=f'save/awq_table/2611210130_{m}_{TAG}_axisalone'; AA=list(csv.DictReader(open(AD+'/archs.csv'))); globals()['FAM']=HFAM
    Fh=fam(load(AD,0,'m_helmet50_32768_h200')); DMG={r['who']:np.mean([Fh[f]-v for f,v in fam(load(AD,int(r['idx']),'m_helmet50_32768_h200')).items()]) for r in AA[1:]}
    globals()['FAM']=FAM8
    for si in sorted({int(r['s0_idx']) for r in R}):
        a=json.loads(DP[si]['arch_json']); s=json.loads(S0[si]['arch_json'])
        P=per(load8(DD,H,L,si),load8(S0P,H,L,si)); obs=mac(P) if P else float('nan')
        loc=float(w@(feats(a)-feats(s))); mp=-(sum(DMG[k]*v for k,v in cells_n(a).items())-sum(DMG[k]*v for k,v in cells_n(s).items()))
        print(f'   budget {S0[si]["budget"]}: observed pick - S0 {obs:+.2f} ({len(P)} fam) | local-price prediction {loc:+.2f} | 2-bit map prediction {mp:+.2f}')
