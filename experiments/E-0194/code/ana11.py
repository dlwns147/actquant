"""ana11.py PREFIX [n]: step 11. Exact split of the head's readout over earlier tokens; C[t,i] = (dH/do_t) . be_i (u_ti . k_i) v_i. Prints the share by age, the lost part's effect, the overlap with repetition, and the words read at the places where the lost part holds back most"""
import sys,glob,os,numpy as np
from multiprocessing import Pool
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16');A=[0,1,8,32,128,512,2048,1<<20];a_=-.0431
def one(f):
    z=np.load(f);q,k,v,g,be,o,gr=(z[n][:,0].astype(np.float32) for n in('q','k','v','g','be','o','grad'));n=len(q);U=np.zeros((n,128),np.float32);C=np.zeros((n,n),np.float32);W=np.zeros((n,n),np.float32);nv=np.linalg.norm(v,axis=1)+1e-9
    for i in range(n-1,-1,-1): U[i]=q[i];c=U[i:]@k[i];W[i:,i]=be[i]*c*nv[i];C[i:,i]=be[i]*c*(gr[i:]@v[i]);U[i:]=g[i]*(U[i:]-be[i]*c[:,None]*k[i])
    t=np.random.default_rng(0).integers(n//2,n,20);e=max(np.linalg.norm((W[x]/nv)@v-o[x])/np.linalg.norm(o[x]) for x in t);ag=np.arange(n)[:,None]-np.arange(n)[None];lost=1-np.exp(np.log1p(a_)*np.clip(ag-8,0,None));P=np.exp(z['pc']);ids=z['ids'];np0=int(z['np0'])
    by=[float(C[(ag>=lo)&(ag<hi)].sum()) for lo,hi in zip(A,A[1:])];L=(C*lost)*(ag>=8);wt=np.abs(W);sz=[float((wt*((ag>=lo)&(ag<hi))).sum(1)[np0:].mean()) for lo,hi in zip(A,A[1:])]
    same=ids[1:n+1] if len(ids)>n else ids[:n];cur=ids[:n];eq=(cur[:,None]==cur[None])&(ag>=8);wo=(wt*(ag>=8));rep=float((wo*eq).sum(1)[np0:].sum()/wo.sum(1)[np0:].sum()),float(eq.sum(1)[np0:].sum()/np.clip(ag>=8,0,1).sum(1)[np0:].sum())
    et=L.sum(1);H=np.argsort(et)[:4];S=[]
    for x in H:
        i=np.argsort(L[x])[:6];S.append((int(x),float(et[x]),float(P[x]),T.decode(ids[max(0,x-24):x+1]),[(int(x-j),float(L[x,j]),T.decode(ids[max(0,j-7):j+1])+' >>'+T.decode(ids[j+1:j+4])) for j in i]))
    src=L.sum(0);u=[float(src[:np0].sum()),float(src[np0:np0+1024].sum()),float(src[np0+1024:].sum())]
    return os.path.basename(f),float(z['H']),e,by,sz,-float(L.sum()),rep,u,S,float(np.sort(et)[:20].sum()/et[et<0].sum()),[float(P[x]) for x in H]
if __name__=='__main__':
    F=sorted(glob.glob(f'/SSD/actquant_rloop/E-0194/dump/{sys.argv[1]}_*.npz'))[:int(sys.argv[2]) if len(sys.argv)>2 else None]
    with Pool(min(8,len(F))) as p: R=p.map(one,F,1)
    w=np.exp([r[1] for r in R]);w=w/w.sum();print('texts',len(R),'reconstruction error, worst',max(r[2] for r in R));av=lambda i:np.tensordot(w,np.array([r[i] for r in R]),1).round(3).tolist()
    print('ages',A);print('signed effect on H by age',av(3));print('size of the readout by age',np.mean([r[4] for r in R],0).round(3).tolist());print('first-order gain when the old part is lost',float(w@[r[5] for r in R]),'(measured +0.47)');print('its source: prompt, first 1,024, rest (negative = holds back)',av(7));print('share of old reading on the same token as now',np.mean([r[6] for r in R],0).round(4).tolist(),'(second = by chance)');print('share of the brake at the 20 strongest places',np.mean([r[9] for r in R]).round(2))
    for r in sorted(R,key=lambda r:-r[1])[:8]:
        print('=====',r[0],'H',round(r[1],2))
        for x,e,p,c,I in r[8][:3]: print(f'  AT {x} effect {e:+.3f} p(close) {p:.3f}: …{c!r}');[print(f'      {-d:6} {s:+.3f} {t!r}') for d,s,t in I]
