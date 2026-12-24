"""eq39.py: step 39, before any accuracy of F: published damage cost (Eq. 8, calib152.npz) of the known plans, and where HX1017 pays more than DB7"""
import numpy as np,torch,collections
R='/SSD/actquant_rloop/';W=R+'work/rloop/experiments/';Z=np.load(W+'E-0128/results/p52/calib152.npz');c=Z['cost'].astype(float);col={int(w):i for i,w in enumerate(Z['widths'])};print(Z.files,c.shape,list(col))
P={}
for n,f in dict(HX=R+'E-0183/plans/HX1017.pt',DB7=R+'E-0189/plans/DB7.pt',W5S=R+'E-0190/plans/W5S.pt',HG7=R+'E-0190/plans/HG7.pt',C9=R+'E-0194/C9.pt',D9=R+'E-0194/D9.pt').items(): p=torch.load(f,weights_only=False,map_location='cpu')['plan'];P[n]=np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
v=lambda b:np.array([c[i,col[int(x)]] for i,x in enumerate(b)])
for n,b in P.items(): x=v(b);print(n,'bits',b.sum(),'Eq8 %.2f'%x.sum(),'largest 10 heads carry %.2f'%np.sort(x)[-10:].sum(),'by width',{int(w):round(float(x[b==w].sum()),2) for w in np.unique(b)},'heads other than DB7',int((b!=P['DB7']).sum()))
d=v(P['HX'])-v(P['DB7']);o=np.argsort(-d)[:10];print('HX pays more',[(int(i//32),int(i%32),int(P['HX'][i]),int(P['DB7'][i]),round(float(d[i]),2)) for i in o])
# two causes side by side (post hoc): E2 = summed closing effect of forgetting only (a of the plan's own widths; E of HX1017 / DB7 / W5S laws, stratified as mk194t.py), Eq8 = damage; closed / right on file
import glob,json
def ld(pt): z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/'+pt))];return np.concatenate([q['E'] for q in z],1).astype(float),np.concatenate([q['H'] for q in z]),[str(x) for q in z for x in q['rid']],list(z[0]['laws'])
E1,H1,_,L1=ld('t9_q*.npz');E2,H2,X2,L2=ld('r9_q*.npz');sel={x['meta']['src'] for c_ in range(4) for x in json.load(open(R+f'E-0191/specs/q_{c_}.json'))['rows']};o=np.array([x not in sel for x in X2]);LN=['HX1017','DB7','W5S'];E=np.concatenate([E1[[L1.index(n) for n in LN]],E2[[L2.index(n) for n in LN]][:,o]],1);h=np.exp(np.concatenate([H1,H2[o]]));w=h*np.exp(-h)*np.concatenate([np.full(len(H1),32/160/len(H1)),np.full(o.sum(),128/160/o.sum())])*100;e={n:np.tensordot(w,E[i],1).ravel() for i,n in enumerate(LN)}
for n in('A9','B9'): p=torch.load(R+f'E-0194/{n}.pt',weights_only=False,map_location='cpu')['plan'];P[n]=np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
Q=dict(HX='HX1017',DB7='DB7',W5S='W5S')
for n,b in P.items():
    s=np.full(768,np.nan)
    for m in('HX','DB7','W5S'): j=np.isnan(s)&(P[m]==b);s[j]=e[Q[m]][j]
    t=b==2;print(n,'Eq8 %.1f'%v(b).sum(),'E of 2-bit heads %+.2f, of the others %+.2f'%(np.nansum(s[t]),np.nansum(s[~t])),'options without E',int(np.isnan(s).sum()))
