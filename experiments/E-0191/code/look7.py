"""look7.py: exploratory, after step 7's verdict: is c_old identified (cos F,W; energy share), is it the pooling, and does the decay slow down where it is identified?"""
import numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'
for p in ('HX1017','DB7','W5S'):
    z=np.load(D+f'lf_{p}.jsonl.life.npz'); s=z['s'].astype(float); lag=z['lag'].tolist(); s0=z['s0'].astype(float); m=np.load(D+f'gm_{p}.jsonl.gain.npz')['mat'].sum(0); g=m[...,0]/m[...,1]
    print('##',p,s.shape)
    PF,PW,FF,WW,FW,PP=(s[...,i] for i in range(6)); d=FF*WW-FW**2; c=(PF*WW-PW*FW)/np.where(d>0,d,np.nan); w=(PW*FF-PF*FW)/np.where(d>0,d,np.nan); cos2=FW**2/np.maximum(FF*WW,1e-30); sh=FF/np.maximum(PP,1e-30); keep=FF/np.maximum(s0[:,None],1e-30); r2=(c*PF+w*PW)/np.maximum(PP,1e-30)
    for lo,hi in ((.03,.2),(.003,.03),(0,.003)):
        k=(-g>=lo)&(-g<hi); print(' shrink',lo,hi,'heads',k.sum())
        for i,l in enumerate(lag):
            if l<8: continue
            a=lambda x:x[:,i][...,k].ravel(); C,co,S,K,R=a(c),a(cos2),a(sh),a(keep),a(r2); id_=(co<.1)&(S>.1); q=np.nanpercentile(C[id_],(25,50,75)).round(2) if id_.sum()>20 else None
            print('  lag',l,'cos2 med',np.nanmedian(co).round(2),'share F/P med',np.nanmedian(S).round(3),'keep',np.nanmedian(K).round(3),'fit r2',np.nanmedian(R).round(2),'| all c med',np.nanmedian(C).round(2),'| identified n',int(id_.sum()),'c q25/50/75',q,'pred',np.median((1+g[k])**max(l-8,0)).round(3))
    # same cells followed 16->32->64->128, identified at both ends
    X,Y,N=[],[],[]
    for a_,b_ in ((16,32),(32,64),(64,128)):
        i,j=lag.index(a_),lag.index(b_); ok=(cos2[:,i]<.1)&(cos2[:,j]<.1)&(sh[:,i]>.1)&(sh[:,j]>.1)&(c[:,i]>.02)&(c[:,j]>.02)&(g>-.2)
        G=np.broadcast_to(g,ok.shape); x=(b_-a_)*np.log1p(G[ok]); y=np.log(c[:,j][ok]/c[:,i][ok]); print('  followed',a_,b_,'n',ok.sum(),'slope',((x*y).sum()/(x*x).sum()).round(2),'r',np.corrcoef(x,y)[0,1].round(2),'by class',[(round(float(np.median(x[t])),3),round(float(np.median(y[t])),3),int(t.sum())) for t in ((G[ok]<-.03),(G[ok]>=-.03)&(G[ok]<-.003),(G[ok]>=-.003)) if t.sum()>10])
