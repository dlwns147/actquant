"""band194.py: the head cost of E-0190/code/anahx190.py (next-token JSD, 8 heads rounded together, KV 3 bit, WikiText; fixed on 12-23) applied unchanged to the four plans it never saw (A9, B9, C9, D9; widths only). Bands 0-9 / 10-17 / 18-23. Beside: closed on the 200 development prompts. cwd experiments/"""
import re,sys,numpy as np,torch
s=open('E-0190/code/anahx190.py').read();exec(s[:s.index("P = dict(")])
R='/SSD/actquant_rloop/';wd=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p,key=int)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
P=dict(HX1017='E-0183/plans/HX1017.pt',HG7='E-0190/plans/HG7.pt',DB7='E-0189/plans/DB7.pt',W5S='E-0190/plans/W5S.pt',W5E='E-0190/plans/W5E.pt',A9='E-0194/A9.pt',B9='E-0194/B9.pt',C9='E-0194/C9.pt',D9='E-0194/D9.pt');C=dict(HX1017=47.2,HG7=45.8,DB7=33.8,W5S=30.8,W5E=31.2,A9=41.0,B9=39.8,C9=36.2,D9=32.2)
W={n:wd(f) for n,f in P.items()};T={};B=((0,9),(10,17),(18,23),(0,23))
for n,b in W.items(): t=np.array([H[h,I.index(int(b[h]))] for h in range(768)])*1e3;T[n]=[t[(L>=x)&(L<=y)].sum() for x,y in B];print(f'{n:7s} closed {C[n]:5.1f} | cost by band',' '.join('%5.2f'%v for v in T[n]),'| widths changed from HX in 10-17:',int((W['HX1017']!=b)[(L>=10)&(L<=17)].sum()),'bits in 10-17',int(b[(L>=10)&(L<=17)].sum()))
from scipy.stats import spearmanr,pearsonr
for nm,S in(('all nine',list(W)),('four unseen',['A9','B9','C9','D9'])): print(nm,{('%d-%d'%B[i]):(round(float(spearmanr([T[n][i] for n in S],[C[n] for n in S])[0]),2),round(float(pearsonr([T[n][i] for n in S],[C[n] for n in S])[0]),2)) for i in range(4)})
np.savez(R+'E-0194/band194.npz',H=H)
