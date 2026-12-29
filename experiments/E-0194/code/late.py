"""late.py (host): the late-only policy L of review 1230-0345 D1: X's queue untouched until its menu admits nothing more; then key rows of state heads at the width they have, least direct price (step 287) a freed byte. Bytes: a head with fewer rows by page, all others by X's ledger. solve(M,p,T) -> events as plan285, last token held"""
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import read287 as R
Q=R.Q;S=Q.S;r7=R.pr(0);W5=[2,3,4,6,8]
def solve(M,p,T,ro=None,both=True):
    r=r7 if ro is None else ro;E,e=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);E=[(n,k,i,(int(w),128) if k=='s' else int(w)) for n,k,i,w in E]
    if e>=p+T: return E,e,e
    e0=e;b=np.full(768,8)
    for n,k,i,w in E:
        if k=='s': b[i]=w[0]
    kc=sum(k=='k' for _,k,*_ in E);n0=128*((e+1)//128);assert n0==e+1
    ix={(int(a),int(c)):j for j,(a,c) in enumerate(zip(Q.WB,Q.RR))};row=np.zeros(768,int);by=np.array([[Q.LEDG[ix[int(x),128]]]+[Q.PAGE[ix[int(x),c]] for c in Q.ROWS[1:]] for x in b],float);kv=S.B4-(S.SV*0).sum();st=96+by[:,0].sum();kd=np.zeros(128,bool)
    for _,k,u,w in E:
        if k=='k': kd[u+64*(3-w)]=1
    # X's last refused step left things as after its last accepted one; whatever X's menu still has goes first
    F=list(E);n=n0
    while n<p+T:
        q=n//128;D=Q.kv.T.ravel()
        while st+S.WIN+q*(S.B4-(S.SV*kd).sum())>M:
            a=~kd;a[64:]&=kd[:64];wi=np.array([W5.index(int(x)) for x in b])
            if a.any(): j=int(np.where(a,D,np.inf).argmin());kd[j]=1;F.append((n,'k',j%64,3-j//64));continue
            m=np.flatnonzero((b>2)&(row==0))
            if len(m): i=int(m[((Q.st[m,0]-Q.st[m,wi[m]])/(by[m,0]-7488)).argmin()]);st-=by[i,0]-7488;b[i]=2;by[i]=[Q.LEDG[ix[2,128]]]+[Q.PAGE[ix[2,c]] for c in Q.ROWS[1:]];F.append((n,'s',i,(2,128)));continue
            f=by[np.arange(768),row][:,None]-by;v=np.where((np.arange(6)>row[:,None])&(f>0),(r.T-r[row,np.arange(768)][:,None])/np.maximum(f,1),np.inf);j=int(v.argmin());best=(v.flat[j],j//6,j%6)
            if best[0]==np.inf: return [x for x in F if x[0]<n],n-1,e0
            _,i,c=best;st-=by[i,row[i]]-by[i,c];row[i]=c;F.append((n,'s',i,(int(b[i]),Q.ROWS[c])))
        n+=128
    return F,p+T,e0
if __name__=='__main__':
    for cl in('N4','N8','N16'):
        p=300;T=S.LIM[cl];M=S.cap(.5,cl,p)
        for d,nm in((0,'cap'),(1.84*2**20,'cap less 1.84 MiB')):
            E,e,e0=solve(M-d,p,T);nr=[x for x in E if x[1]=='s' and x[3][1]<128];row={}
            for n,k,i,w in nr: row[i]=w[1]
            print(cl,nm,'X ends',e0-p,'L ends',e-p,'of',T,'| heads cut in rows',len(row),'mean rows %.0f'%np.mean([row.get(i,128) for i in range(768)]),'row damage at the end %.1f m nats a token (first order)'%(1e3*sum(r7[Q.ROWS.index(c),i] for i,c in row.items())))
