"""price271.py (host): step 271b, does the NEED weight change the choice? Prices from own-token labels, cut 4,224, weights need | ones, same texts (run271p.sh parts)
frozen (log 12-29 17:19): DEAD if rank correlation of price a byte >= .97 (state and KV apart) AND the queues share >= 95 % of freed bytes at .50 / .60 (counters, N8 median prompt).
Shared bytes, fixed here before any output: sum over tokens and units of min(freed by a, freed by b) / sum of max, averaged over the common range (end state alone says nothing where all is at 2 bit). Halves: the same numbers between two halves of the texts, one weight.
usage price271.py [LO-HI ...]"""
import sys,glob,os,numpy as np,sched179 as S
from scipy.stats import spearmanr
P=sys.argv[1:] or ['0-2','2-4','4-6','6-8'];H=os.path.dirname(os.path.abspath(__file__));m=S.menu(H+'/cells_all.npz',[])
def load(w):
    Z=[np.load(S.O+f'p271_{w}_{p}.npz') for p in P];g=lambda k:np.concatenate([z[k] for z in Z]);n=len(g('rids'));U=lambda a:np.moveaxis(a[...,[1,0]],3,2).reshape(n,-1,64,2)
    assert all(int(z['kvsign'])==1 and int(z['kref'])==4 for z in Z)
    x=dict(sI=g('st_I').sum(-1).reshape(n,-1,768,5)/2,sS=g('st_S1').reshape(n,-1,768,5)**2/2,kI=U(g('kv_I').sum(-1))/2,kS=U(g('kv_S1'))**2/2);assert all(np.isfinite(v).all() for v in x.values());return g('rids').tolist(),x
r,N=load('need');r1,O=load('ones');assert r==r1;n=len(r);print(n,'texts',r)
def freed(pr,M,p,T):
    e,end=S.solve('Q',M,p,T,*pr,m,0);F=np.zeros((T+1,832),np.float32);cur=np.full(768,8)
    for t,k,i,w in e:
        if k=='s': F[t-p:,i]+=S.B[S.W.index(cur[i])]-S.B[S.W.index(w)];cur[i]=w
        else: F[t-p:,768+i]+=4096*np.maximum(np.arange(t-p,T+1)+p,0)//128
    return F,end-p
G=[('counters',3955,7031)]+[('N8',int(np.median([a for a,_ in S.prompts('N8')])),12288)]
def capp(name,r,p,T): return int(r*(S.UB+S.WIN+((p+T)//128)*S.B4)) if name=='counters' else S.cap(r,'N8',p)
def cmp(a,b):
    i,j=np.nonzero(m[:,:4]);d=(S.B[4]-S.B[:4])[j];o=['state %.3f'%spearmanr(a[0][i,j]/d,b[0][i,j]/d)[0],'KV %.3f'%spearmanr(a[1].ravel(),b[1].ravel())[0]]
    for g,p,T in G:
        for r in(.5,.6):
            M=capp(g,r,p,T);(A,x),(C,y)=(freed(q,M,p,12288) for q in(a,b));e=min(x,y);A,C=A[:e+1],C[:e+1];s=slice(0,768);k=slice(768,None);f=lambda s:np.minimum(A[:,s],C[:,s]).sum()/max(1,np.maximum(A[:,s],C[:,s]).sum())
            o.append(f'{g} .{int(100*r)} shared {100*f(slice(None)):.1f} % (state {100*f(s):.1f}, KV {100*f(k):.1f}; state share of freed {100*A[:,s].sum()/A.sum():.0f} | {100*C[:,s].sum()/C.sum():.0f}; holds {x} | {y})')
    return ' | '.join(o)
al=np.arange(n);pN,pO=S.prices(N,al),S.prices(O,al);print('NEED against ONES:',cmp(pN,pO))
h=[al[::2],al[1::2]]
print('halves, NEED:',cmp(S.prices(N,h[0]),S.prices(N,h[1])));print('halves, ONES:',cmp(S.prices(O,h[0]),S.prices(O,h[1])))
print('across weight AND half:',cmp(S.prices(N,h[0]),S.prices(O,h[1])))
x,_=S.load(S.O+'p179h_k1');pX=S.prices(x,np.arange(32));print("X's price on file against ONES:",cmp(pX,pO));print("X's price on file against NEED:",cmp(pX,pN))
q=(pN[0]/np.maximum(pO[0],1e-12));print('need / ones price: state 2 bit median %.3f, 4 bit %.3f; KV 4 > 3 %.3f, 3 > 2 %.3f; total KV / total state'%(np.median(q[:,0]),np.median(q[:,2]),*np.median(pN[1]/pO[1],0)),[round(float(z[1].sum()/z[0][:,0].sum()),3) for z in(pN,pO)])
