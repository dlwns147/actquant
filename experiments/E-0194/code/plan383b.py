"""plan383.py (host): step 383, IS THE LOSS OF OUR PRICE THAT IT WAS TAKEN ON ANOTHER STATE CODE THAN Op RUNS? Op = X's cuts: prices p164h (X's code: dither, read-shaped rounding, write correction), run on the plain nearest code at every write. Step 380 has the same price on the plain code (16 texts, rule 1 = every write). Queues from each price at Op's KV cuts and state bytes (mk383.follow's rule). No GPU"""
import glob,json,numpy as np,sched179 as S,mk179 as K9,mkw322 as W
from scipy.stats import spearmanr
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';H=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz')['half'];B=[(0,8),(8,16),(16,32),(32,64),(64,1e9)];LY=np.arange(768)//32
A=[]
for f in sorted(glob.glob(D+'pr380_q35_[0-3].jsonl.price.npz')):
    z=np.load(f);A+=[z[f'red_{i}'].reshape(2,3,768,2,5)[:,:,:,0] for i in range(len(z['rids']))]
A=np.stack(A);print('texts',len(A),'widths',S.W)          # text, rule 9|1, kind, head, width 8 6 4 3 2
P=np.load(W.GGA);wg=P['widths'].tolist();perm=[wg.index(w) for w in(8,6,4,3,2)];x,src=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));st=np.asarray(st,float);print('ours',st.shape)
C={'gga':P['cost'][:,:5].astype(float)}
ours=st.reshape(768,-1);print('ours median by column',np.median(ours,0));C['X code']=ours
inv=[(8,6,4,3,2).index(w) for w in S.W]
for r,n in((1,'plain'),(0,'plain/9')):
    for k,t in enumerate(('coh','folds','writes')):
        c=np.nanmean(A[:,r,k],0)[:,inv]
        if np.isfinite(c).all(): C[n+' '+t]=c
for r,n in((1,'plain'),(0,'plain/9')):          # p186: the SAME rule as sched179.prices: larger of the two sums, 8 bit taken off, never falling as the width falls
    c=np.maximum(np.nanmean(A[:,r,0],0),np.nanmean(A[:,r,2 if r==1 else 1],0))[:,inv];c=c-c[:,4:];C[n+' our rule']=np.maximum(np.maximum.accumulate(c[:,::-1],1)[:,::-1],0)
m=S.menu('cells_all.npz',[])
def order(c):
    c=np.minimum.accumulate(c[:, ::1],1) if (np.diff(c,axis=1)>0).any() else c
    Hh=[S.hull(c[h],m[h]) for h in range(768)];O=[];q=np.zeros(768,int);v=lambda h:(c[h,Hh[h][q[h]][1]]-c[h,Hh[h][q[h]][0]])/(S.B[Hh[h][q[h]][0]]-S.B[Hh[h][q[h]][1]]) if q[h]<len(Hh[h]) else np.inf
    r=np.array([v(h) for h in range(768)])
    while np.isfinite(r).any(): h=int(r.argmin());a,b=Hh[h][q[h]];O.append((h,S.W[a],S.W[b]));q[h]+=1;r[h]=v(h)
    return O
by=lambda v:sum(K9.c(int(y)) for y in v)
assert order(C['gga'])==W.gga_queue()
i4=S.W.index(4);i3=S.W.index(3);i2=S.W.index(2);print('rank agreement of prices at 4 / 3 / 2 bit with gga | with X code');
for n,c in C.items(): print(' %-14s'%n,*('%.2f'%spearmanr(c[:,i],C['gga'][:,i])[0] for i in(i4,i3,i2)),'|',*('%.2f'%spearmanr(c[:,i],C['X code'][:,i])[0] for i in(i4,i3,i2)))
for cl in('u50','v50'):
    t=json.load(open(f'{K9.SP}/q179{cl}Op0.json'))['rows'][0]['meta']['tab'];g=np.full(768,8);G=[]
    for n,e in t:
        for v,hs in e.get('m',[]): g[hs]=v
        G.append((n,g.copy()))
    R={'Op itself':[q for _,q in G]}
    for n,c in C.items():
        O=order(c);w=np.full(768,8);i=0;L=[];bw=by(w)
        for _,q in G:
            b=by(q)
            while bw>b and i<len(O): h,a,z=O[i];i+=1;assert w[h]==a;bw+=K9.c(z)-K9.c(a);w[h]=z
            L.append(w.copy())
        R[n]=L
    T=np.diff([n for n,_ in G]+[G[-1][0]+128]);print(cl,'| k head-tokens at 2 bit: layers 0-4, rest | half life 64+ at <=3 bit, last cut -3 | last-cut widths 8 6 4 3 2 | bytes placed unlike Op, Og (share of heads, token mean)')
    for n,L in R.items():
        L=np.stack(L);two=((L==2)*T[:,None]).sum(0)/1e3;q=L[-3];print(' %-14s'%n,int(two[LY<5].sum()),int(two[LY>4].sum()),'|',int((q[H>=64]<=3).sum()),'|',*[int((q==w).sum()) for w in(8,6,4,3,2)],'| %.2f %.2f'%tuple(np.average((L!=np.stack(R[k])).mean(1),weights=T) for k in('Op itself','gga')))
