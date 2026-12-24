"""who71.py: post hoc, after step 71. Layers 8-15: the 76 heads F1 cuts and the 35 HX1017 cuts: published damage (Eq. 8) and its concentration, memory, mean-law sums. CPU"""
import torch,numpy as np
A='/SSD/actquant_rloop/';Z=np.load(A+'work/rloop/experiments/E-0128/results/p52/calib152.npz');c=Z['cost'].astype(float);co={int(w):i for i,w in enumerate(Z['widths'])}
W=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
F,H=W('E-0194/F1.pt'),W('E-0183/plans/HX1017.pt');L=np.arange(768)//32;dm=lambda b:np.array([c[i,co[int(x)]] for i,x in enumerate(b)]);dF,dH=dm(F),dm(H);m=(L>=8)&(L<16)
u=np.load(A+'E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0) if __import__('os').path.exists(A+'E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz') else None
mem=(1/np.clip(-u[...,0,1]/u[...,0,0],1e-4,None)).ravel() if u is not None else np.load(A+'E-0191/out/coef/RES16.npz')['mem'].ravel()
f,h=[np.load(A+f'E-0191/out/coef/{n}_lin.npz') for n in('FU','HU')]
for n,s in(('F1 cuts (76)',m&(F<H)),('HX cuts (35)',m&(F>H)),('same width',m&(F==H))):
    i=np.where(s)[0];o=i[np.argsort(-np.abs(dF-dH)[i])];print(n,len(i),'damage F1 %.2f HX %.2f'%(dF[i].sum(),dH[i].sum()),'memory 10/50/90',np.percentile(mem[i],(10,50,90)).round(1).tolist(),'a sums F1 %.2f HX %.2f'%(f['a'].ravel()[i].sum(),h['a'].ravel()[i].sum()),'| largest difference (layer,head,F1,HX,dF,dH,mem)',[(int(k//32),int(k%32),int(F[k]),int(H[k]),round(float(dF[k]),2),round(float(dH[k]),2),round(float(mem[k]),1)) for k in o[:8]])
