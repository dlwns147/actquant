"""sched317.py (host, numpy; step 317 c): ONE queue over the state heads' formats (bits, write period P = queue slots + 1) and the KV units, X's search unchanged: next = least damage a token for a byte freed now.
A head's nodes: bits 2 3 4 6 8 x P 1 2 4 9 (served widths only, sched179.menu). EXACT BYTES: a slot is v 128 + scale 2 + g 4 + beta 2 = 136 B a head and k 256 B once a key head (two value heads), so the k slots of a pair are the LONGER of its two queues; the hull is taken over the pair's 400 joint nodes with those bytes (each head keeps a format of its own).
Start = (8, 9) both; steps = lower hull of (bytes, damage) from there, bytes always fall, so P may RISE when bits fall.
Damage = max(I, S1^2) / 2 / 2,048 as read300a.py, minus the head's own (8 bit, P 9), all periods on the SAME 16 texts (p300_* = period 9, p317_P_*); made monotone in bits at a period and in P at a width. KV prices = fill_price.npz (they do not depend on the write rule).
 valid            frozen check (plan, 12-30 20:5x): at each period the sum over heads orders 8 < 6 < 4 < 3 < 2 bit and is within 1.6 x of step 317's measured whole state at 6, 4, 3 bit; writes ../pair_price.npz (d [768, 5, 4], kv, rids)
 forecast         KL of the queue against G (period 9 only) up to G's reach; prices of one half of the texts choose, the other half judges, both ways"""
import sys,glob,numpy as np,sched179 as S
from verify179 import grid
PS=(1,2,4,9);W=S.W;MEAS={(8,1):.40,(8,9):.14,(6,1):2.63,(6,9):.67,(4,1):15.96,(4,2):9.94,(4,4):6.98,(4,9):4.66,(3,1):37.59,(3,2):26.89,(3,4):19.12,(3,9):12.92,(2,4):244.,(2,9):158.9}
CNT=768*5
def raw():
    I=[];S1=[];ids=None
    for P in PS:
        Z=[np.load(f) for f in sorted(glob.glob(S.O+(f'p317_{P}_*-*.npz' if P<9 else 'p300_*-*.npz')))];g=lambda k:np.concatenate([z[k] for z in Z]);r=g('rids').tolist();ids=ids or r;assert len(set(r))==len(r) and set(ids)<=set(r),(P,len(r));i=[r.index(x) for x in ids];I.append(g('st_dr_I')[i]);S1.append(g('st_dr_S1')[i])
    return np.stack(I,-1),np.stack(S1,-1),ids                                  # [text, part, 768, 5, period]
def price(I,S1,t):
    f=np.maximum(I[t].mean((0,1)),(S1[t]**2).mean((0,1)))/2/2048;f=f-f[:,4:,3:];f=np.maximum.accumulate(f[:,::-1],1)[:,::-1];return np.maximum(np.maximum.accumulate(f[:,:,::-1],2)[:,:,::-1],0)
CODE=np.array([S.B[i]-264*8 for i in range(5)]);SL=np.array(PS)-1
_i,_j=np.divmod(np.arange(20),4);PB=CODE[_i][:,None]+CODE[_i][None]+136*(SL[_j][:,None]+SL[_j][None])+256*np.maximum(SL[_j][:,None],SL[_j][None]);TOP=19
SWAP=None      # node set of the plain-swap arm S: every width at 8 slots but 2 bit, whose place 3 bit + 3 slots takes (same bytes); the search is the same
SWAPS={4*w+3 for w in(1,2,3,4)}|{4*1+2}
LEGAL=True      # a head's bits never rise again, and its slots rise only together with a fall of its bits (12-30 21:2x: the free pair hull had raised a partner's bits, which nothing can give back)
def hull(da,db,oa,ob,ps):
    """a pair -> [(node a, node b)], start first; node = 4 width + period"""
    n=lambda ok:[x for x in range(20) if (ok[_i[x]] or SWAP and _i[x]==1 and _j[x]==2 and ok[0]) and _j[x] in ps and (not SWAP or x in SWAP)];A,Bn=n(oa),n(ob);D=da.ravel()[A][:,None]+db.ravel()[Bn][None];Y=PB[np.ix_(A,Bn)];c=(A.index(TOP),Bn.index(TOP));o=[(TOP,TOP)]
    while 1:
        f=Y[c]-Y;wa,wb=_i[A],_i[Bn];ja,jb=_j[A],_j[Bn];la=(wa<wa[c[0]])|(wa==wa[c[0]])&(ja<=ja[c[0]]);lb=(wb<wb[c[1]])|(wb==wb[c[1]])&(jb<=jb[c[1]]);f=np.where(la[:,None]&lb[None],f,0) if LEGAL else f;g=np.where(f>0,(D-D[c])/np.maximum(f,1),np.inf)
        if not np.isfinite(g).any(): return o
        lo=g.min();e=np.where(g<=lo+1e-18,Y,1<<60);c=np.unravel_index(int(e.argmin()),e.shape);o.append((A[c[0]],Bn[c[1]]))
def solve(M,p,T,d,kv,m,ps=(0,1,2,3)):
    """-> events [(n, 's', head, (width index, period index)) | (n, 'k', unit, width)], last token held; M = cap less the counters"""
    H=[hull(d[2*i],d[2*i+1],m[2*i],m[2*i+1],ps) for i in range(384)];q=np.zeros(384,int);r=np.full(384,np.inf);f=np.zeros(384);dm=lambda i,x:d[2*i].flat[x[0]]+d[2*i+1].flat[x[1]]
    def upd(i):
        r[i]=np.inf
        if q[i]+1<len(H[i]): a,b=H[i][q[i]:q[i]+2];f[i]=PB[a]-PB[b];r[i]=max(dm(i,b)-dm(i,a),0)/f[i]
    for i in range(384): upd(i)
    D=kv.T.ravel();cut=np.zeros(128,bool);s=float(S.UB);E=[]
    for n in grid(p,p+T):
        b=n//128
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:
            a=~cut;a[64:]&=cut[:64];x=np.where(a,D/(S.SV*b),np.inf) if b else np.full(128,np.inf);j=int(x.argmin());i=int(r.argmin())
            if x[j]==r[i]==np.inf: return [e for e in E if e[0]<n],n-1
            if r[i]<=x[j]:
                o,w=H[i][q[i]:q[i]+2];E+=[(n,'s',2*i+z,divmod(w[z],4)) for z in(0,1) if w[z]!=o[z]];s-=f[i];q[i]+=1;upd(i)
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
def ledger(E,p,e,M):
    """own count at every grid token, from the events only"""
    st=np.full((768,2),(4,3));u=np.full(64,4);i=0;KB={4:1114112//64,3:851968//64,2:589824//64}
    for n in grid(p,e):
        while i<len(E) and E[i][0]<=n:
            _,k,h,v=E[i];i+=1
            if k=='s': st[h]=v
            else: u[h]=v
        x=st[:,0]*4+st[:,1];by=S.UB-768*S.B[4]+PB[x[::2],x[1::2]].sum()+S.WIN+n//128*sum(KB[int(w)] for w in u);assert by<=M,(n,by,M)
    return st,u
def kl(E,p,T,d,kv):
    x=np.zeros((2,T+1));c=[(4,3)]*768
    for n,k,i,v in E:
        if k=='s': x[0,n-p]+=d[i][v]-d[i][c[i]];c[i]=v
        else: x[1,n-p]+=kv[i,3-v]
    return np.cumsum(x,1)[:,:T]
def main():
    I,S1,ids=raw();N=len(ids);kv=np.load('../fill_price.npz')['kv'];m=S.menu('cells_all.npz',[]);d=price(I,S1,np.arange(N))
    f=np.maximum(I.mean((0,1)),(S1**2).mean((0,1))).sum(0)/2/2048*1e3;fs=[S.O+f'm294_c19_{p}.npz' for p in('0-4','4-8')];z6=np.concatenate([np.load(x)['kl'][:,0] for x in fs]).mean(0)/2.048;assert abs(z6[2]/MEAS[6,9]-1)<.02,('6 bit P 9 does not repeat',z6);MEAS.update({(6,2):z6[0],(6,4):z6[1]})      # the two controls missing in step 317 a (p156)
    ok=True;print(N,'texts; whole state, m nats a token: price / measured')
    for k,P in enumerate(PS):
        o=all(f[i,k]>f[i+1,k] for i in range(4));z={w:f[W.index(w),k]/MEAS[w,P] for w in W if (w,P) in MEAS};g=o and all(1/1.6<=v<=1.6 for w,v in z.items() if w in(3,4,6));ok&=g;print(f' P {P}:',dict(zip(W,f[:,k].round(2))),'ratio',{w:round(v,2) for w,v in z.items()},'order',o,'->','VALID' if g else 'NOT VALID')
    print('ALL VALID' if ok else 'NOT ALL VALID')
    if 'valid' in sys.argv: np.savez('../pair_price.npz',d=d,kv=kv,rids=np.array(ids),periods=np.array(PS));return
    R=np.random.default_rng(0).permutation(N);h=[price(I,S1,R[:N//2]),price(I,S1,R[N//2:])];p=400
    for k in('N4','N8','N16'):
        for r in(.5,.6):
            T=S.LIM[k];M=S.cap(r,k,p)-CNT;o=[]
            for z in(0,1):
                E0,e0=solve(M,p,T,h[z],kv,m,(3,));E1,e1=solve(M,p,T,h[z],kv,m);c=min(e0,e1)-p;ledger(E0,p,e0,M);st,u=ledger(E1,p,e1,M);o.append((kl(E0,p,T,h[1-z],kv)[:,:c].sum(),kl(E1,p,T,h[1-z],kv)[:,:c].sum(),e0-p,e1-p))
            o=np.array(o).mean(0);cnt={f'{W[a]}b{PS[b]-1}s':int(((st==(a,b)).all(1)).sum()) for a in range(5) for b in range(4)};print(f'{k} .{int(100*r)}: nats G {o[0]:.2f}, pairs {o[1]:.2f} = x{o[1]/o[0]:.3f}; reach {o[2]:.0f} -> {o[3]:.0f}; end formats',{a:b for a,b in cnt.items() if b})
if __name__=='__main__': main()
