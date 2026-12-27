"""con178.py (host; pt: container): step 178, the write law of EVERY state head at EVERY width of its path (6 4 3 2 bit), held at A2F's law, so that the search may take single steps. Uniform plans (all 768 heads at one width) measure 768 cells a run; a cell = (head, width)
WHY   step 177 missed .03 by a few heads: median |d b| .017, worst 10 of 299 hold 40 % (floor178.txt). So a cell is SERVED or not, one by one, and an unserved cell is taken off the head's path; no pooled miss kills the rest
CONSTANTS  con177.table() (from the law of that width, target A2F); at A2's own width A2F's constants exactly
  const     V178w{6,4,3,2}_cmp.npz (E-0191/out/coef), specs s178f{w} = fit texts
  refit     secant step from s178f{w} (con177.refit's formula) -> V178bw{w}, specs s178g{w} = fit texts again
  final     a cell takes the constants of the round with the smaller miss (b, c) on the fit texts; served: |d b|, |d c| <= .05 there, a at most .25 of the distance without loss or |d a| <= .001 -> V178cw{w}, specs s178v{w} = the 16 unused texts, cells178.npz
  verdict   SERVED cells on the unused texts against s177lRv: PASS a width if mean |d| of b and c <= .03 and cells off by more than .1 are at most 5 %. Unserved cells are never used
  pt        E-0194/V178w{w}.pt plan files (container)"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import numpy as np,con177 as C
WS=(6,4,3,2);CO=C.CO;J=lambda w:int(np.searchsorted(C.WD,w));fit=lambda n:C.fit(C.gram(C.E+n))[0].reshape(768,3)
def shape(d): return {k:(v.reshape(24,32).astype(np.float32) if np.size(v)==768 else v) for k,v in d.items()}
def const():
    T=C.table()
    for w in WS: v=np.full(768,J(w));d=C.pack(v,T);d['target']=C.target()[0].reshape(24,32,3);C.new(CO+f'V178w{w}_cmp.npz',d);C.put(f's178f{w}',f'V178w{w}',f'V178w{w}',C.rows('s149lf','X'));print(w,'bit: cells at A2\'s own width',int((~d['use']).sum()),'| paper reasons',{k:int(x[:,J(w)].sum()) for k,x in T['no'].items()})
def refit():
    t=C.target()[0];lg=lambda v:np.log(np.maximum(1+v,.2))
    for w in WS:
        z=np.load(CO+f'V178w{w}_cmp.npz');m=z['use'].ravel();G=C.gram(C.E+f's178f{w}');l=C.fit(G)[0].reshape(768,3);n=len(G);Q=np.stack([C.fit(np.delete(G,i,0))[0].reshape(768,3) for i in range(n)]);d={k:z[k] for k in z.files};show(w,'round 1, fit texts',l-t,m)
        for i,k in((1,'bh'),(2,'ch')): D=lg(l[:,i])-lg(t[:,i]);v=(n-1)/n*((lg(Q[...,i])-lg(Q[...,i]).mean(0))**2).sum(0);y=np.clip(np.exp(np.log1p(z[k].ravel().astype(float))-D*np.maximum(0,1-v/np.maximum(D*D,1e-30)))-1,-.5,3);d[k]=np.where(m,y,z[k].ravel()).reshape(24,32).astype(np.float32)
        x=z['x'].ravel();d['x']=np.where(m,np.maximum(np.minimum(0,(1+x)*(1+t[:,0])/np.maximum(1+l[:,0],.05)-1),-.499),x).reshape(24,32);C.new(CO+f'V178bw{w}_cmp.npz',d);C.put(f's178g{w}',f'V178w{w}',f'V178bw{w}',C.rows('s149lf','X'))
def show(w,s,d,m): d=np.abs(d[m]);print(f'{w} bit, {s}: {int(m.sum())} cells, |d| mean a b c {d.mean(0).round(4).tolist()}, median {np.median(d,0).round(4).tolist()}, b or c off by > .05 {int((d[:,1:].max(1)>.05).sum())}, > .1 {int((d[:,1:].max(1)>.1).sum())}')
def final():
    t=C.target()[0];U=C.table()['law'];o={}
    for w in WS:
        A,B=(np.load(CO+f'V178{r}w{w}_cmp.npz') for r in('','b'));a,b=fit(f's178f{w}')-t,fit(f's178g{w}')-t;m=A['use'].ravel();miss=lambda d:np.abs(d[:,1:]).max(1);k=miss(b)<=miss(a);d=np.where(k[:,None],b,a);show(w,'round 2',b,m);show(w,'better of both',d,m)
        s=(miss(d)<=.05)&((np.abs(d[:,0])<=.25*np.abs(U[:,J(w),0]-t[:,0]))|(np.abs(d[:,0])<=.001));s|=~m;K=k.reshape(24,32);e={q:(np.where(K,B[q],A[q]) if q in('bh','ch','x') else A[q]) for q in A.files};C.new(CO+f'V178cw{w}_cmp.npz',e);C.put(f's178v{w}',f'V178w{w}',f'V178cw{w}',C.rows('s153lA2ru','X'));o[f's{w}']=s;print('   served',int(s.sum()),'of 768')
    C.new(HERE+'/cells178.npz',o)
def verdict():
    h=fit('s177lRv');S=np.load(HERE+'/cells178.npz');ok=[]
    for w in WS:
        d=fit(f's178v{w}')-h;m=np.load(CO+f'V178w{w}_cmp.npz')['use'].ravel();q=S[f's{w}']&m;show(w,'SERVED, unused texts',d,q);show(w,'unserved, told',d,~S[f's{w}']);e=np.abs(d[q]);p=e[:,1:].mean(0).max()<=.03 and (e[:,1:].max(1)>.1).mean()<=.05;ok.append(p);print('  ',w,'bit','PASS' if p else 'FAIL')
    print('STEP 178 LAW',dict(zip(WS,ok)))
def pt():
    import torch
    for w in WS: f=C.A_+f'E-0194/V178w{w}.pt';assert not os.path.exists(f),f;torch.save(C.planfile(np.full(768,w)),f);print('written',f)
if __name__=='__main__': dict(const=const,refit=refit,final=final,verdict=verdict,pt=pt)[sys.argv[1]]()
