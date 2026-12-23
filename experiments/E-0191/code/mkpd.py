"""mkpd.py: step 17 plans. WP = W5S with the heads HX1017 gives MORE bits at HX1017's width; WD = W5S with the heads HX1017 gives FEWER bits at HX1017's width. Diagnostic plans, bytes not equal"""
import torch, copy, numpy as np
D='/SSD/actquant_rloop/'; L=lambda f:torch.load(D+f,map_location='cpu',weights_only=False); w,h=L('E-0190/plans/W5S.pt'),L('E-0183/plans/HX1017.pt')
print({k:(type(v).__name__,(v if not isinstance(v,(dict,list,tuple)) and not torch.is_tensor(v) else len(v))) for k,v in w.items()}); print([type(x).__name__+str(getattr(x,'shape','')) for x in w['plan'][0]], [x.dtype for x in w['plan'][0] if torch.is_tensor(x)])
b=lambda o:np.stack([np.asarray(o['plan'][i][0]) for i in range(24)]); W,H=b(w),b(h); by=lambda x:float(x.sum()*128*128/8)
s=[all(torch.equal(torch.as_tensor(w['plan'][i][j]),torch.as_tensor(h['plan'][i][j])) for i in range(24)) for j in range(1,len(w['plan'][0]))]; print('other plan fields equal:',s)
for n,m in (('WP',H>W),('WD',H<W)):
    o=copy.deepcopy(w)
    for i in range(24):
        x=o['plan'][i][0]; y=torch.as_tensor(h['plan'][i][0]); k=torch.as_tensor(m[i])
        if torch.is_tensor(x): x[k]=y[k].to(x.dtype)
        else: raise SystemExit('not a tensor')
    N=b(o); assert (N==np.where(m,H,W)).all(); torch.save(o,D+f'E-0191/plans/{n}.pt'); print(n,'heads changed',int(m.sum()),'by layer',m.sum(1).tolist(),'code bytes W5S %.0f -> %.0f (HX1017 %.0f)'%(by(W),by(N),by(H)),'changes',dict(zip(*[v.tolist() for v in np.unique([f'{int(p)}>{int(q)}' for p,q in zip(W[m],H[m])],return_counts=True)])))
