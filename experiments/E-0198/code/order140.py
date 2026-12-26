"""order140.py: did arm R choose other blocks than H, and how much attention lay on the 2-bit blocks? From OUT.reads.npz of R (its own texts). H's choice is replayed on the same texts: the same number of blocks a width, oldest first"""
import glob,numpy as np,mk140r as Y
X=Y.X;E=X.E;A=[];Q=[];C=[];F=[]
for f in sorted(glob.glob(E+'d40aR_0[0-7].jsonl.reads.npz')):
    z=np.load(f);q=np.load(f.replace('reads','j107'));low={}
    for r,n,b,w in z['low']: low.setdefault(r,[]).append((n,b,w))
    o=0;tr=[]
    for r,n,u in z['rn']: m=z['mass'][o:o+8*u].reshape(8,u).mean(0);o+=8*u;tr.append((r,n,m))
    for r,n,m in tr:
        L=[x for x in low.get(r,[]) if x[0]<n];two=[b for _,b,w in L if w==2 and b<len(m)];thr={b for _,b,w in L if w==3 and b<len(m)}-set(two)
        if two: k=len(two);A.append((m[two].sum(),m[:k].sum(),m.sum(),k/len(m),np.mean([b<k for b in two]),n-q['plen'][r]))
        elif thr: k=len(thr);C.append((m[list(thr)].sum(),m[:k].sum(),m.sum(),k/len(m),np.mean([b<k for b in thr])))
        if len(m)>20: F.append((m/m.sum())[:20]*len(m))
    for r,v in low.items():
        t=[b for _,b,w in v if w==2]
        if len(t)>=8: Q.append(np.mean(np.array(t[:8])<4))
A,C=np.array(A),np.array(C)
for n,x in(('at 3 bit, before any 2-bit block',C),('at 2 bit',A)): p=x[:,3]<.9;x=x[p];print(n,len(x),'readings with under 90 %% of the blocks lowered: share of the stored blocks lowered %.2f; attention mass on them, R %.4f, oldest first %.4f, all stored blocks %.3f; lowered blocks that oldest first lowers too %.2f'%(x[:,3].mean(),x[:,0].mean(),x[:,1].mean(),x[:,2].mean(),x[:,4].mean()))
print('mass a block / mean block, by number from the start (blocks 0 ..):',np.round(np.mean(F,0),2).tolist());print('share of blocks 0 to 3 among the first 8 taken to 2 bit',np.mean(Q))
