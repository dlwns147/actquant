"""mk127.py (container, CPU): step 132: plan D32e = mk128's equal window weight on mk126's W32 recipe with conversion + plain coding error after EVERY write (price127 at SN=1, G, own labels); checks that the deployed channels of price127 repeat those of price103"""
import os,sys,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk126.py')).read();A='/SSD/actquant_rloop/';R=('0-8','8-16')
for x,y in(('w122','p122'),('w125','p125')):
    for r in R: u,v=np.load(A+f'E-0191/out/f/p129_{x}_{r}.npz'),np.load(A+f'E-0191/out/f/{y}_own_{r}.npz');assert len(u['rids'])==8 and u['rids'].tolist()==v['rids'].tolist();a,b=u['st_G'][...,:2],v['st_G'];print(x,r,'deployed price against price103, relative',float(abs(a-b).sum()/b.sum()),'snapshot / deployed total',float(u['st_G'][...,2].sum()/b.sum()))
def r(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
i=s.index("F=dict(m=");j=s.index(";U={w:",i);s=s[:i]+"F=dict(w=[f'p129_{x}_{g}' for x in('w122','w125') for g in('0-8','8-16')])"+s[j:]
r("(('W32','w',2),('V32','w',1),('W16b','b',2))","(('D32e','w',2),)");r("['st_G'][...,:e].sum(-1)","['st_G'][...,[0,2]].sum(-1)");r("c=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/{f}.npz')['st_G'][...,[0,2]].sum(-1) for f in F[t]]),(0,1)).reshape(768,5)","q=np.nanmean(np.concatenate([np.load(A+f'E-0191/out/f/{f}.npz')['st_G'][...,[0,2]].sum(-1) for f in F[t]]),1).reshape(-1,768,5);assert len(q)==32;B=np.nansum(q[:,:,0]-q[:,:,4],1);assert (B>0).all();print('share of benefit by window',np.sort(B/B.sum())[::-1][:5].round(3));c=np.nanmean(q/B[:,None,None],0)");exec(compile(s,'mk127','exec'))
o_=o;w_=b_(A.replace(A,'')+'E-0194/E32.pt');print('same width as E32',round(float((b==w_).mean()),3))
