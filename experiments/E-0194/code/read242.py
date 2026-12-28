"""read242.py: step 242 by the reading frozen 12-29 03:59; writes level240_<text>.npz (arm c, windows 0-64, 64-256, 256-1024, 1024-1536) for fit240.py"""
import numpy as np
T=['c000T','c012T','c016T','c029T'];Z=[np.load(f'../long242_{t}.npz') for t in T];R=np.stack([z['res'] for z in Z]).astype(float);WN=Z[0]['WN'];L=[r-p for p,r in WN];AR=list(str(Z[0]['AR']));AR='czrmp'
for t,r in zip(T,R):
    g=[(0,1),(2,3),(4,5),(6,)];o=np.stack([sum(r[:,:,0,w][...,[0,1,3]]*L[w] for w in G)/sum(L[w] for w in G) for G in g],2);np.savez(f'../level240_{t}.npz',res=o)
E=R[...,-1,0]/np.maximum(R[...,-1,1],1e-30);c=E[:,:,:,0]   # text head width
print('(1) 4 > 2 bit, read error, texts of 4: L0h16',int((c[:,16,1]>c[:,16,3]).sum()),'L0h17',int((c[:,17,1]>c[:,17,3]).sum()))
rev=((c[:,:,1]>c[:,:,2])|(c[:,:,1]>c[:,:,3])).sum(0)>=3;r3=(c[:,:,2]>c[:,:,3]).sum(0)>=3;X=np.load('../expo242.npz');print('heads with 4 bit above 3 or 2 in 3 of 4 texts',rev.sum(),'| 3 above 2:',r3.sum(),'| by layer',np.bincount(np.where(rev)[0]//32,minlength=24).tolist())
for k in X: e=X[k][1,:,1]>=.5;e3=X[k][1,:,2]>=.5;print('(2)',k,'X at 4 bit >= 1,024 tokens:',e.sum(),'reversed',(e&rev).sum(),f'= {100*(e&rev).sum()/e.sum():.1f} %','| at 3 bit',e3.sum(),'with 3 above 2 bit',(e3&r3).sum())
F=R[...,-1,3]
for x in(16,17): print('(3) L0h%d state error at 4 bit: z %.1f r %.1f -> removed %.0f %%'%(x,F[:,x,1,1].mean(),F[:,x,1,2].mean(),100*(1-F[:,x,1,2].mean()/F[:,x,1,1].mean())),'| (4) p / c',round(F[:,x,1,4].mean()/F[:,x,1,0].mean(),2),'read',round(E[:,x,1,4].mean()/E[:,x,1,0].mean(),2))
sc=(R[...,-1,7]/np.maximum(R[...,2:3,-1,7],1e-30)).mean(0);f=F.mean(0);W=(6,4,3,2)
for i,w in enumerate(W): s=sc[:,i,0];d=f[:,i,1]-f[:,i,2];print(w,'bit: scale over the reference one, arm c, quantiles .5 .9 .99 max',np.quantile(s,(.5,.9,.99,1)).round(2),'heads > 1.5:',int((s>1.5).sum()),'by layer',np.bincount(np.where(s>1.5)[0]//32,minlength=24).tolist(),'| state error mean over heads c z r m p',f[:,i].mean(0).round(2),'read error',E[:,:,i].mean((0,1)).round(3))
for x in(16,17): 
    print('L0h%d'%x,'terms a write, last window (carried share lost, noise, cross) arm z:',[(round(float((R[:,x,i,1,-1,3]).mean()),2),round(float(R[:,x,i,1,-1,5].mean()),4),round(float(R[:,x,i,1,-1,6].mean()),4)) for i in range(4)],'arm r',[(round(float((R[:,x,i,2,-1,3]).mean()),2),round(float(R[:,x,i,2,-1,5].mean()),4),round(float(R[:,x,i,2,-1,6].mean()),4)) for i in range(4)])
