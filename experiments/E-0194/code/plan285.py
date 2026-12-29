"""plan285.py (host): step 285, the queue of X with kept key rows in the menu, over the whole output. A state head's place = (bits 8 6 4 3 2, kept key rows 128 112 96 80 64 48); a step may lower either or both, never raise one (rows dropped are gone; the row order of a head is fixed, so sets are nested).
Damage of a place = sel284.py's: X's own price of the width x (output error of the form / of the whole head at that width), 8-bit level taken off. KV prices, cap, window, ledger of KV = X's. Bytes of a place = 256 B pages, codes (16 b r) and the rest (own bytes less codes, shrinking with r) apart, + 4 B a page; X itself keeps its ledger bytes (its table = sched179's)
usage: plan285.py  -> forecast against X, both under X's prices"""
import io,sys,contextlib,numpy as np
_a=sys.argv;sys.argv=['x'];t=open(__file__.replace('plan285','sel284')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(compile(t[:t.index('dx,dt=')]+'dx=xp(e)\n','sel284','exec'),globals())
sys.argv=_a
_,kv=S.prices(x,np.arange(32));ROWS=[128,112,96,80,64,48];J=[BS.index(128 if r==128 else -r) for r in ROWS]
D=dx(slice(None))[0][:,J];D=np.minimum.accumulate(D[::-1],0)[::-1]*1. if False else D      # [5 widths, 6 rows, 768]
D=D-D[4,0]
for i in range(3,-1,-1): D[i]=np.maximum(D[i],D[i+1])
for j in range(1,6): D[:,j]=np.maximum(D[:,j],D[:,j-1])
D=D.reshape(30,768).T;D[:,24]=0
WB=np.repeat(W,6);RR=np.tile(ROWS,5);code=16*WB*RR;led=1344+(BY[np.repeat(np.arange(5),6)]-1344)*RR//128;rest=led-code;P=lambda v,g=256:(-(-v//g)*g)
pg=P(code)+P(rest);PAGE=pg+4*(pg//256);LEDG=led
MONO=(WB[None]<=WB[:,None])&(RR[None]<=RR[:,None])       # [from, to]
def solve(M,p,T,by=PAGE,D=D,kvp=None,ok=None,hor=None):
    """-> events [(n,'s',head,(bits,rows)) | (n,'k',unit,width)], last token held, state places"""
    by=np.asarray(by,float);K=(kv if kvp is None else kvp).T.ravel();cur=np.full(768,24);cut=np.zeros(128,bool);s=96+768*by[24];E=[];ii=np.arange(768);al=MONO if ok is None else MONO&ok[None]
    def best(i): f=by[cur[i]]-by;r=np.where(al[cur[i]]&(f>0),np.maximum(D[i]-D[i,cur[i]],1e-30)/np.maximum(f,1),np.inf);j=int(r.argmin());return r[j],j
    z=[best(i) for i in ii];r=np.array([a for a,_ in z]);w=np.array([b for _,b in z])
    for n in S.grid(p,p+T):
        b=n//128
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:
            a=~cut;a[64:]&=cut[:64];x_=np.where(a,K/(S.SV*b),np.inf) if b else np.full(128,np.inf);j=int(x_.argmin());i=int(r.argmin())
            if x_[j]==np.inf and r[i]==np.inf: return [e for e in E if e[0]<n],n-1,cur
            if r[i]<=x_[j]: q=w[i];E.append((n,'s',i,(int(WB[q]),int(RR[q]))));s-=by[cur[i]]-by[q];cur[i]=q;r[i],w[i]=best(i)
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T,cur
def rates(E,p,T):
    d=np.zeros((2,T+1));cur=np.full(768,24);ix={(int(a),int(b)):i for i,(a,b) in enumerate(zip(WB,RR))}
    for n,k,i,w in E:
        if k=='s': j=ix[w if isinstance(w,tuple) else (w,128)];d[0,n-p]+=D[i,j]-D[i,cur[i]];cur[i]=j
        else: d[1,n-p]+=kv[i,3-w]
    return np.cumsum(d,1)[:,:T],cur
if __name__=='__main__':
    print('bytes ledger | page:',{(int(a),int(b)):(int(l),int(q)) for a,b,l,q in zip(WB,RR,LEDG,PAGE) if b in(128,64,48)})
    p=300
    for cl in('N4','N8','N16'):
        for c in(.4,.5,.6):
            M=S.cap(c,cl,p);T=S.LIM[cl];EX,eX=S.solve('Q',M,p,T,st,kv,np.ones((768,5),bool),0);o=[('X',EX,eX)]
            for nm,by,ok in(('K page',PAGE,None),('K ledger',LEDG,None),('W page',PAGE,RR==128)):
                E,e_,_c=solve(M,p,T,by,ok=ok);o.append((nm,E,e_))
            m=min(a[2] for a in o)-p;print(f'{cl} {c}: common range {m} tokens')
            for nm,E,e_ in o:
                d,cur=rates(E,p,T);b=np.array([(WB[i],RR[i]) for i in cur]);t0=[n-p for n,k,*_ in E if k=='s'];u=np.full(64,4)
                for n,k,i,w in E:
                    if k=='k': u[i]=w
                print(f'  {nm:9s} reach {e_-p:6d} | nats to common end {d[:,:m].sum():7.2f} = state {d[0,:m].sum():6.2f} + KV {d[1,:m].sum():6.2f} | steps {len(t0)}, more than one a head {len(t0)-len(set(i for n,k,i,_ in E if k=="s"))} | end bits {b[:,0].mean():.2f} rows {b[:,1].mean():.0f}, KV {u.mean():.2f}')
