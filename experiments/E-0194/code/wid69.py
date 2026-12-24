"""wid69.py: post hoc, after step 69. Where F1's and HX1017's widths differ by band: counts, published damage (Eq. 8), mean law sums, width swaps in layers 8-15 with memory. CPU"""
import torch,numpy as np
A='/SSD/actquant_rloop/';Z=np.load(A+'work/rloop/experiments/E-0128/results/p52/calib152.npz');c=Z['cost'].astype(float);co={int(w):i for i,w in enumerate(Z['widths'])}
W=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
F,H=W('E-0194/F1.pt'),W('E-0183/plans/HX1017.pt');L=np.arange(768)//32;dm=lambda b:np.array([c[i,co[int(x)]] for i,x in enumerate(b)]);dF,dH=dm(F),dm(H)
z={n:np.load(A+f'E-0191/out/coef/{n}_lin.npz') for n in('FU','HU')}
for a in(0,8,16):
    m=(L>=a)&(L<a+8);f,h=F[m],H[m];ct=lambda b:{w:int((b==w).sum()) for w in(2,3,4,6,8)}
    print('layers %d-%d'%(a,a+7),'mean bits F1 %.2f HX %.2f'%(f.mean(),h.mean()),'F1',ct(f),'HX',ct(h),'| F1 fewer %d more %d'%((f<h).sum(),(f>h).sum()),'| damage F1 %.2f HX %.2f, in heads F1 cut %.2f / %.2f, raised %.2f / %.2f'%(dF[m].sum(),dH[m].sum(),dF[m][f<h].sum(),dH[m][f<h].sum(),dF[m][f>h].sum(),dH[m][f>h].sum()),'| law sums a b c F1',[round(float(z['FU'][k].ravel()[m].sum()),1) for k in 'abc'],'HX',[round(float(z['HU'][k].ravel()[m].sum()),1) for k in 'abc'])
m=(L>=8)&(L<16);o=[i for i in np.where(m&(F<H))[0]];o.sort(key=lambda i:-(dF[i]-dH[i]))
print('per layer F1 cuts',{l:int(((L==l)&(F<H)).sum()) for l in range(8,16)},'raises',{l:int(((L==l)&(F>H)).sum()) for l in range(8,16)})
print('layers 8-15, heads F1 gives fewer bits (layer,head,F1,HX,damage F1,HX):',[(int(i//32),int(i%32),int(F[i]),int(H[i]),round(dF[i],3),round(dH[i],3)) for i in o[:25]])
