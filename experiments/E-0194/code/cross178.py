"""cross178.py (host, numpy, no GPU): damage a byte freed of a state head against a KV head's cut, by the number of tokens held. price R (priceR164.npz: damage a token = price, k = 1), last widths A2. State byte saving is fixed, KV saving grows with tokens. Prints medians, thirds and the token count where the byte-weighted averages cross"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import numpy as np,main164 as M,solve164r as S,statistics
P=S.RF.load(os.path.join(HERE,'priceR164.npz'))
G=M.groups('c');k,v=max(G.items(),key=lambda x:len(x[1]));p=statistics.median_low(sorted(v));C,w,cap,H=S.case(P,'N16',p,'one')
print('fields',[a for a in vars(C)],'S',C.S,'U',C.U,'K',C.K,'prompt',p,'H',H,'state bytes freed',int(C.B.sum()))
a=P['a_st'][C.x];kv=P['a_kv'];print('damage a token, 1e-3 nats: state all heads %.3f; cheap 70 %% of bytes %.4f; KV 4>3 all %.3f; KV 3>2 all %.3f'%(1e3*a.sum(),1e3*np.sort(a)[:int(.7*len(a))].sum(),1e3*kv[:,0].sum(),1e3*kv[:,1].sum()))
o=np.argsort(a/C.B);cb=np.cumsum(C.B[o])/C.B.sum()
print('tokens | damage a token per MB freed (1e-3 nats): state, by byte quantile 25 50 70 90 | KV 4>3 median head, KV 3>2 median head | share of state bytes cheaper than the median 4>3, 3>2')
for n in(1024,2048,4096,8192,12288,16384,24576):
    i=int(np.argmin(abs(C.n-n)));sv=C.sv[C.S:,i] if C.sv.shape[0]==C.U else C.sv[i,C.S:];d=np.r_[kv[:,0],kv[:,1]]
    q=np.where(sv>0,d/np.maximum(sv,1),np.nan)*1e9;s=(a/C.B)*1e9;m3,m2=np.nanmedian(q[:64]),np.nanmedian(q[64:]);z=[s[o][np.searchsorted(cb,x)] for x in(.25,.5,.7,.9)]
    print(n,int(C.n[i]),' '.join('%.3f'%x for x in z),'| %.3f %.3f | %.2f %.2f'%(m3,m2,C.B[s<m3].sum()/C.B.sum(),C.B[s<m2].sum()/C.B.sum()))
