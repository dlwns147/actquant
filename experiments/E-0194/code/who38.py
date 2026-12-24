"""who38.py: step 38 read. In which heads does the compensation add forgetting (a cured V minus a as deployed M), by width, memory, overlap with S77 / the 22 / E77; summed closing effect of the change where E is on file"""
import numpy as np,torch
R='/SSD/actquant_rloop/';C=R+'E-0191/out/coef/';l=lambda n,x='a':np.load(C+n+'_lin.npz')[x].ravel();M,V=l('LMa0'),l('LVa0');p=torch.load(R+'E-0194/C9.pt',weights_only=False,map_location='cpu')['plan'];B=np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);mem=np.load(C+'RES16.npz')['mem'].ravel();S,T,E=(l(n)<-.01 for n in('S77','L22','E77'));d=V-M
print('sum a deployed %.2f cured %.2f'%(M.sum(),V.sum()),'heads more forgetting by >.005:',int((d<-.005).sum()),'less',int((d>.005).sum()))
for w in(2,3,4,6,8): m=B==w;print('width',w,int(m.sum()),'a %.4f -> %.4f'%(M[m].mean(),V[m].mean()),'change sum %.2f, positive (state grows) before %d after %d'%(d[m].sum(),(M[m]>.002).sum(),(V[m]>.002).sum()))
for n,m in(('S77',S),('22',T),('E77',E),('memory > 40',mem>40),('memory < 5',mem<5)): print(n,int(m.sum()),'a %.4f -> %.4f, share of the added forgetting %.2f'%(M[m].mean(),V[m].mean(),d[m].sum()/d.sum()))
lt=1/(1/mem-np.minimum(M,0));lt2=1/(1/mem-np.minimum(V,0))
print('longest shortenings (head, width, native memory, life deployed -> cured):',[(int(i//32),int(i%32),int(B[i]),int(mem[i]),int(lt[i]),int(lt2[i]),bool(S[i]),bool(T[i])) for i in np.argsort(lt2/lt)[:25]])
import glob
def ld(pt): z=[np.load(f) for f in sorted(glob.glob(R+'E-0194/'+pt))];return np.concatenate([q['E'][0] for q in z]).astype(float).mean(0).ravel(),list(z[0]['laws']),z[0]['law'][0,0].ravel()
e1,_,la=ld('r9_q*.npz');e2,_,_=ld('t9_q*.npz');sl=lambda e:e/np.minimum(la,-1e-3)     # log hazard per unit of a
for n,e in(('random texts',e1),('selected texts',e2)): x=sl(e)*d;print(n,'predicted change of the log closing chance from the added forgetting: sum %+.2f; as deployed against exact %+.2f; cured %+.2f'%(x.sum(),(sl(e)*M).sum(),(sl(e)*V).sum()),'top heads',[(int(i//32),int(i%32),int(B[i]),int(mem[i]),round(float(M[i]),3),round(float(V[i]),3),round(float(x[i]),2)) for i in np.argsort(-abs(x))[:10]])
print('largest changes of a (head, width, memory, before, after)',[(int(i//32),int(i%32),int(B[i]),int(mem[i]),round(float(M[i]),3),round(float(V[i]),3)) for i in np.argsort(-abs(d))[:25]])
pos=(M>.002)|(V>.002);print('heads whose state GROWS (a > .002)',[(int(i//32),int(i%32),int(B[i]),int(mem[i]),round(float(M[i]),3),round(float(V[i]),3)) for i in np.where(pos)[0]])
