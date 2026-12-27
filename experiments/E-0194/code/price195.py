"""price195.py (host): step 195, the forgetting INSIDE the price. x[head] <= 0, one a head, used at 4, 3, 2 bit, 0 at 6 and 8 (frozen form of step 186): the x of least closed-loop damage summed over 4, 3, 2 bit (12 texts, f186_c grid), kept 0 where the mean gain is under 1 standard error.
price'(h, w) = price(h, w) x D(h, w, x_h) / D(h, w, 0), D = measured damage of a head held at w with that x (replay186). Writes ../k195.npz: x [768], ratio [768, 5] for widths 2 3 4 6 8. Prints the forecast: same queue, menu open"""
import glob,os,sys,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/';z=[np.load(f) for f in sorted(glob.glob(B+'f186_c*.npz'))];W=z[0]['W'].tolist();X=z[0]['X'];s=np.concatenate([a['s'] for a in z]).astype(float);T=len(s);D=(s**2).mean(-1).reshape(T,768,4,len(X))/2;h=np.arange(768);i0=list(X).index(0);print('widths',W,'x',X.tolist(),T,'texts')
ok=X<=0
def pick(d): d=np.where(ok,d,np.inf);b=d.mean(0).argmin(-1);g=d[:,h,i0]-d[:,h,b];return np.where(g.mean(0)>g.std(0,ddof=1)/len(d)**.5,b,i0)
def tab(t): b=pick(D[t][:,:,:3].sum(2));m=D[t].mean(0);r=np.ones((768,5));[r.__setitem__((slice(None),w),m[h,w,b]/np.maximum(m[h,w,i0],1e-12)) for w in range(3)];return X[b],r      # not capped at 1: where x adds damage at one width, the price says so (partner p98)
if __name__=='__main__':
    x,r=tab(np.arange(T));np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','k195.npz'),x=x,ratio=r);print('heads with x < 0:',int((x<0).sum()),'| values',dict(zip(*[v.tolist() for v in np.unique(x,return_counts=True)])),'| median ratio of these at 2,3,4 bit',np.round(np.median(r[x<0][:,:3],0),2))
    p=np.random.default_rng(0).permutation(T);A,H=p[:T//2],p[T//2:];q=[]
    for a,b in((A,H),(H,A)):
        xa,_=tab(a);j=np.array([list(X).index(v) for v in xa]);m=D[b].mean(0);q.append([(m[:,w,i0].sum(),m[h,w,j].sum()) for w in range(3)])
    print('held-out damage, all heads at one width, none > with x:',{W[w]:np.round(np.mean([v[w] for v in q],0),1).tolist() for w in range(3)})
    import sched179 as S
    x32,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x32,np.arange(32));m=S.menu('cells_all.npz',());st2=st*r;st2=np.maximum.accumulate(st2[:,::-1],1)[:,::-1]
    for k in('N4','N8','N16'):
        T_=S.LIM[k];p0=300;M=S.cap(.5,k,p0);o=[]
        for c in(st,st2):
            E,e=S.solve('Q',M,p0,T_,c,kv,m,0);w=np.full(768,4);dn={};kd=[]
            for ev in E:
                if ev[1]=='s': dn.setdefault(ev[2],[]).append((ev[0],ev[3]))
            def bits(n,dn=dn): return np.array([([8]+[b for t,b in dn.get(i,[]) if t<=n])[-1] for i in range(768)],float)
            o.append((e-p0,len(E),bits,E))
        g=[p0+int(T_*f) for f in(.25,.5,.75,.85)];print(k,'reach',o[0][0],o[1][0],'| state mean code bits at',g,[round(o[0][2](n).mean(),2) for n in g],'>',[round(o[1][2](n).mean(),2) for n in g],'| heads at another width',[int((o[0][2](n)!=o[1][2](n)).sum()) for n in g])
