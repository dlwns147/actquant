"""expo210.py (step 210): share of head x token time that arm X spends at each state width, and heads there at the last token (3-bit exposure)"""
import numpy as np,plan207 as V;S=V.S
D,kv,_=V.price(True);P=V.paths(D);v3=sum(any(V.OPT[s[0]][0]==3 for s in q) for q in P);print('heads whose path visits 3 bit',v3,'of 768')
for r in(.5,.6):
    for k in S.LIM:
        T=S.LIM[k];a=np.zeros(9);z=np.zeros(9);W=0
        for p,wt in list(S.prompts(k))[::8]:
            E,e=V.solve(S.cap(r,k,p),p,T,P,kv);w=np.full(768,8);t0=p;c=np.zeros(9)
            for n,q,i,o in E:
                if q!='v': continue
                c+=np.bincount(w,minlength=9)*(n-t0);t0=n;w[i]=o[0]
            c+=np.bincount(w,minlength=9)*(e-t0);a+=wt*c/768/(e-p);z+=wt*np.bincount(w,minlength=9);W+=wt
        print(r,k,'time share %',{b:round(100*a[b]/W,1) for b in(8,6,4,3,2)},'heads at the end',{b:round(z[b]/W) for b in(8,6,4,3,2)},flush=True)
