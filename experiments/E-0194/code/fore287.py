"""fore287.py (host): X against the queue with kept rows at the DIRECT prices (read287.py), forecast under those same prices, both charged; page bytes for the new one"""
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import read287 as R
Q=R.Q;S=Q.S;st=Q.st;W=Q.WB
for o,nm in((0,'energy'),(1,'effect')):
    r=R.pr(o);D=np.stack([st[:,[2,3,4,6,8].index(b)]+r[Q.ROWS.index(q)] for b,q in zip(Q.WB,Q.RR)],1);Q.D=D
    for cl in('N4','N8','N16'):
        for c in(.4,.5,.6):
            p=300;M=S.cap(c,cl,p);T=S.LIM[cl];EX,eX=S.solve('Q',M,p,T,st,Q.kv,np.ones((768,5),bool),0);o_=[('X',EX,eX)]
            for n,by in(('K page',Q.PAGE),('K ledger',Q.LEDG)): E,e,_=Q.solve(M,p,T,by,D=D);o_.append((n,E,e))
            m=min(a[2] for a in o_)-p;L=[]
            for n,E,e in o_:
                d,cur=Q.rates(E,p,T);b=np.array([(Q.WB[i],Q.RR[i]) for i in cur]);L.append(f'{n} reach {e-p} nats {d[:,:m].sum():.2f} (state {d[0,:m].sum():.2f}) end bits {b[:,0].mean():.2f} rows {b[:,1].mean():.0f}, heads cut in rows {(b[:,1]<128).sum()}, rate at common end {1e3*d[:,m-1].sum():.1f}')
            print(nm,cl,c,' | '.join(L))
