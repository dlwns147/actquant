"""comp191.py (host; step 191): the queue of arms Q / Y with OUR price (half max(I, S), closed loop, all writes) against the same queue with GGA+PW's published cost (st_G, kv_G: squares of gradient x error entry by entry, summed; no signs, no build-up over writes), same menu, bytes, cap, KV code.
How many choices differ, and what does our held-out price say of both (chosen on 16 texts, priced on the other 16, both ways)? The judge of the last line is OUR price, so it can only say whether the choice matters by that measure; a difference must be tested on measured KL / right answers"""
import os,numpy as np,glob,sched179 as S
from scipy.stats import spearmanr
q=S.O+'p179h_k1';x,_=S.load(q);O=S.O
g=lambda Z,k:np.concatenate([z[k] for z in Z]);z=[np.load(O+f'p164h_s0_{p}.npz') for p in S.P4.PARTS];Z=[np.load(f) for f in sorted(glob.glob(q+'_*-*.npz'))];rid,rk=g(z,'rids').tolist(),g(Z,'rids').tolist();i=[rk.index(r) for r in rid]
sG=g(z,'st_G').sum(-1).reshape(32,3,768,5)/2;kG=np.moveaxis(g(Z,'kv_G').sum(-1)[i][...,[1,0]],3,2).reshape(32,3,64,2)/2
def pG(t):
    s=sG[t].mean((0,1))/2048;s=s-s[:,4:];return np.maximum(np.maximum.accumulate(s[:,::-1],1)[:,::-1],0),kG[t].mean((0,1))/2048
m=S.menu('cells178.npz',[]);A=np.arange(32);so,ko=S.prices(x,A);sg,kg=pG(A)
print('rank correlation of prices: state by width 2 3 4 6',[round(spearmanr(so[:,j],sg[:,j])[0],3) for j in range(4)],'KV 4>3, 3>2',[round(spearmanr(ko[:,j],kg[:,j])[0],3) for j in(0,1)],'; level ours / GGA: state',round(so[:,0].sum()/sg[:,0].sum(),2),'KV',round(ko.sum()/kg.sum(),2))
def fin(E,upto=None):
    w=np.full(768,8);k=np.full(64,4)
    for n,c,i,v in E:
        if upto is None or n<=upto: (w if c=='s' else k)[i]=v
    return w,k
by=lambda w:sum(S.B[S.W.index(v)] for v in w)
for r in(.5,.6):
    for c in('N4','N8','N16'):
        p=500;T=S.LIM[c];M=S.cap(r,c,p);out=[]
        E1,e1=S.solve('Q',M,p,T,so,ko,m,0);E2,e2=S.solve('Q',M,p,T,sg,kg,m,0);last=min(e1,e2);d=[]
        for n in np.linspace(p,last,9)[1:]:
            (w1,k1),(w2,k2)=fin(E1,n),fin(E2,n);d.append((int(n-p),int((w1!=w2).sum()),round((by(w1)+S.UB-14598240)*0+w1.mean(),2),round(w2.mean(),2),round(k1.mean(),2),round(k2.mean(),2)))
        ev=[]
        for a,b in((A[::2],A[1::2]),(A[1::2],A[::2])):
            o,gg,t=S.prices(x,a),pG(a),S.prices(x,b);L=[]
            for y in(o,gg): E,e=S.solve('Q',M,p,T,*y,m,0);L.append((S.rates(E,p,T,*t).sum(0),e-p))
            k=min(l[1] for l in L);ev.append([l[0][:k].sum() for l in L])
        ev=np.mean(ev,0);print(f'r {r} {c}: reach {e1-p} / {e2-p}; held-out damage by our price, nats: ours {ev[0]:.2f}, GGA score {ev[1]:.2f} ({100*(ev[1]/ev[0]-1):+.0f} %)\n    tokens, state heads at another width, mean state bits ours / GGA, mean KV bits ours / GGA:',d)
