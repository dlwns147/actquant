"""prop194.py: what separates the heads only DB7 lets forget (84) from those both plans let forget (399) and those neither does, from saved per-write moments of the exact row X and of the codec (law runs). CPU, no accuracy"""
import numpy as np, torch
R='/SSD/actquant_rloop/work/rloop/experiments/E-0191/';C='/SSD/actquant_rloop/E-0191/out/coef/';d,h=(np.load(C+n+'_lin.npz')['a'] for n in('LDa','LHa'));f,g=d<-.01,h<-.01;S=dict(both=f&g,only_DB7=f&~g,only_HX=g&~f,neither=~f&~g)
def pl(p): q=torch.load(p,map_location='cpu',weights_only=False)['plan'];return np.array([q[k][0].numpy() for k in sorted(q)])
W={'DB7':pl('/SSD/actquant_rloop/E-0189/plans/DB7.pt'),'HX1017':pl('/SSD/actquant_rloop/E-0183/plans/HX1017.pt')};print('widths');[print(n,{k:{int(b):int((w[m]==b).sum()) for b in np.unique(w[m])} for k,m in S.items()}) for n,w in W.items()]
def auc(x,m,k): a,b=x[m],x[k];return (a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean()
for p in('HX1017_ou','DB7_u1'):
    z=np.load(R+f'calls/law_out/{p}.jsonl.gain.npz');G=z['gram'].astype(float).sum(0);print('==',p,'text sets',len(z['text']))
    Q=dict(change_per_write=np.sqrt(G[...,1,1]/G[...,0,0]),entering_write=np.sqrt(G[...,2,2]/G[...,0,0]),size=np.sqrt(G[...,0,0]),shrink_along_itself=G[...,0,1]/G[...,0,0])
    for n,q in Q.items():
        A=[auc(q[l],S['only_DB7'][l],S['both'][l]) for l in range(24) if S['only_DB7'][l].any() and S['both'][l].any()]
        print(f'{n:20}',{k:np.percentile(q[m],[25,50,75]).round(4).tolist() for k,m in S.items()},'AUC only_DB7 > both',auc(q,S['only_DB7'],S['both']).round(2),'within layer',np.mean(A).round(2))
