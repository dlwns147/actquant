"""feat217.py (host, CPU): per head, from the 8-bit law replay's Gram (O old, D decay+erase, E new): rate = -<O,D>/<O,O> a token (share of old content replaced), half life in tokens, u = |D+E|^2/|E|^2 (1 = new, 0 = rewriting what is held). How do HX1017's 2-bit heads (step 217's fL) differ from the rest?"""
import json,re,io,zipfile,pickle,numpy as np
s=open('mk143.py').read();i=s.index('def bits(f):');exec(s[i:s.index('\nsize=lambda',i)])
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';b=bits(A+'E-0183/plans/HX1017.pt').ravel()
d=json.load(open(A+'E-0191/specs/q179c50V_fS1.json'));w=np.full(768,8)
for q,K,h in d['rows'][0]['meta']['tab'][0][1]['v']: w[h]=q
z=np.load(A+'E-0194/b/s142lu.jsonl.gain.npz');print(z.files,z['gram'].shape)
g=z['gram'].astype(float).sum(0).reshape(768,4,4);r=-g[:,0,1]/g[:,0,0];H=np.log(2)/np.clip(r,1e-9,None);u=1+(g[:,1,1]+2*g[:,1,2])/g[:,2,2];N=g[:,2,2]/g[:,0,0]
np.savez(A+'E-0194/feat217.npz',rate=r,half=H,u=u,new=N,hx=b,x=w)
q=lambda v:np.round(np.percentile(v,[10,25,50,75,90]),3).tolist()
for n,m in(('HX 2 bit',b==2),('HX 3 bit or more',b>2)): print(n,m.sum(),'half life',q(H[m]),'u',q(u[m]),'X last widths',{k:int((w[m]==k).sum()) for k in(8,6,4,3,2)})
from scipy.stats import spearmanr
for n,v in(('half',H),('u',u),('new',N)): print(n,'spearman with HX bits %.2f, X bits %.2f'%(spearmanr(v,b)[0],spearmanr(v,w)[0]))
