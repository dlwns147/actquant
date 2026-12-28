"""rat207b.py: read-error ratios of (bits, K) against (bits, 8) from law207's last pass (deployed write: RSR, correction, dither) in place of queue204's (neither) -> rat207b.npz; and what the plan of arm V becomes; heads over 1.5 x the exact norm at the options they end on"""
import numpy as np,plan207 as V
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';W=V.W;r=np.zeros((768,5,4));x=r.copy()
for i,w in enumerate(W):
    z=np.load(f'{D}s207l{w}.jsonl.npz');r[:,i]=z[f'{w}|read2'].reshape(5,768)[:4].T;x[:,i]=z[f'{w}|norm2'].reshape(5,768)[:4].T
q=np.nan_to_num(r/r[:,:,3:].clip(1e-12),nan=1e3,posinf=1e3);old=np.load(V.F);print('ratio medians new\n',np.median(q,0).round(2),'\nold\n',np.median(old['rat'],0).round(2),'\nrank r a width, K=0',[round(float(np.corrcoef(np.log(q[:,i,0]).argsort().argsort(),np.log(old['rat'][:,i,0]).argsort().argsort())[0,1]),2) for i in range(5)])
np.savez_compressed('rat207b.npz',rat=q,W=W,K=V.KS);S=V.S
def show(t):
    d,kv,_=V.price();P=V.paths(d);X8=V.paths(V.price(True)[0]);last=np.array([p[-1][0] for p in P]);print(t,'final (rows 2 3 4 6 8, K 0 2 4 8)\n',np.bincount(last,minlength=20).reshape(5,4),'heads over 1.5x at their final option',int((x.reshape(768,20)[np.arange(768),last]>1.5).sum()))
    for k in S.LIM:
        T=S.LIM[k];o=[];hv=[]
        for p,wt in list(S.prompts(k))[::10]:
            M=S.cap(.5,k,p);E,e=V.solve(M,p,T,P,kv);_,g=V.solve(M,p,T,X8,kv);o.append((e-p,g-p));c=np.array([q[0][0] for q in P])
            for n,a,i,op in E:
                if a=='v': c[i]=V.OPT.index(op)
            hv.append((x.reshape(768,20)[np.arange(768),c]>1.5).sum())
        print(t,k,'.50 reach V, X',np.mean(o,0).round(),'heads over 1.5x at the end',np.mean(hv))
show('OLD');V.F='rat207b.npz';show('NEW')
