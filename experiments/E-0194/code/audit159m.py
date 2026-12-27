"""audit159m.py (host, numpy): check of floor159m.py by separate arithmetic, POST HOC as that script is. Same records (f163m, f158), prices from the 16 fit texts only, 1,536 exchanges and 192 matched rows of the 16 withheld texts.
FLOORS  F03 = as floor159m (mean of 8 > 6 of g00 to g03) | F0 F1 F2 F3 = one group only | min = lowest group at each window | f161 = none of these records: price164.npz (level fit on f161's own 8-bit-to-A2 rows, other widths) | none = no floor taken off
RIVALS, all with the floor once an event: widths = the middle widths' own curves | share = the group's 8 > last damage x its share of the bytes (widths ignored) | spread = B always. Also the exchanges where g is not in B, and those where widths and share name different sides
MATCHED  B row above the floor against the share rule on the SAME text's own 8 > last rows; floor of the text also estimated from the text itself (its lowest row), which the fit floor knows nothing of"""
import numpy as np,price159 as PR,price159m as PM,forks159m as FM,os
B=PR.D+'b/';Q=PM.pair(PM.load(B,'fit'),PR.load(B,'fit'));T=PM.pair(PM.load(B,'test'),PR.load(B,'test'));m,_,w,h=PM.tables(Q);mid=PM.curves(m,*PM.tables(Q)[1:]);L=PM.curL(w,h,np.ones(16));A=FM.stage_bytes()/1e6;ed=np.array(PR.WINS);sx={6:0,4:1}
def at(c,M): u=np.arange(1,M+1);return c[...,np.searchsorted(ed[:,1],u,side='right')]
P4=np.load('price164.npz');mm=lambda W:np.log2([(a*(b-1))**.5 for a,b in W]);f161=np.interp(mm(PR.WINS),mm(((1,65),(65,257),(257,1025),(1025,2049),(2049,4097))),P4['floor'])
g8=PR.fill(np.nanmean(m[:,0],0));FL=dict(F03=np.mean(g8[:4],0),**{f'F{i}':g8[i] for i in range(4)},min=g8.min(0),f161=f161,none=np.zeros(PR.NW))
r=np.random.default_rng(2);ht=np.array([t[0][1] for t in T]);ix=[np.concatenate([r.choice(np.nonzero(ht==t)[0],(ht==t).sum()) for t in(0,1)]) for _ in range(4000)]
def ci(v): v=np.asarray(v,float);b=[np.nanmean(v[i]) for i in ix];return f'{np.nanmean(v):.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]'
print('nats in 7,168 tokens, floors:',{k:round(float(v@(ed[:,1]-ed[:,0])),2) for k,v in FL.items()})
for nm,fl in FL.items():
    up=np.maximum(np.stack([mid[0],mid[1],L])-fl,0);E=[];Y=[]
    for i,(t,o) in enumerate(T):
        W=t[6];M=len(W);one={int(k[1:]):float(v[1][:M]@W) for k,v in o[4].items() if v[0]['b'] is None};D=at(up,M)@W;f=float(at(fl,M)@W);own=min(list(one.values())+[float(z@W) for z in t[4].values()])
        for q,z in t[4].items():
            b=sum(A[sx[s],g] for g,s in q);kb=float(z@W);pw=sum(D[sx[s],g] for g,s in q);ps=sum(A[sx[s],g]/A[2,g]*D[2,g] for g,s in q);sm=lambda fl_:sum(A[sx[s],g]/A[2,g]*(one[g]-fl_) for g,s in q)-(kb-fl_);Y.append((i,sm(f)/b,(ps-pw)/b,sm(own)/b,sm(0)/b))
            for g,k in one.items(): E.append((i,k/A[2,g]-kb/b,(f+D[2,g])/A[2,g]-(f+pw)/b,(f+D[2,g])/A[2,g]-(f+ps)/b,g in dict(q)))
    E,Y=np.array(E),np.array(Y);y=E[:,1]>0;rt=lambda c,k=None:np.array([((E[:,c]>0)==y)[(E[:,0]==i)&(True if k is None else k)].mean() if ((E[:,0]==i)&(True if k is None else k)).any() else np.nan for i in range(16)]);a,b=rt(2),rt(3);d=(E[:,2]>0)!=(E[:,3]>0);n=E[:,4]==0
    print(f'{nm:5} widths {ci(a)} | share {ci(b)} | widths - share {ci(a-b)} | g not in B: {ci(rt(2,n))} against {ci(rt(3,n))} | the two differ in {d.sum()}: widths right {ci(rt(2,d)) if d.any() else ""}')
    q=lambda c:ci([Y[Y[:,0]==i,c].mean() for i in range(16)]);print(f'      matched, middle saves, nats a text and MB: measured {q(1)} (floor of the text itself {q(3)}; no floor {q(4)}), forecast {q(2)}; rows with a saving {100*(Y[:,1]>0).mean():.0f} %; texts {int(sum(Y[Y[:,0]==i,1].mean()>0 for i in range(16)))} of 16')
    if nm=='F03': print('      right by text',np.round(a,2).tolist())
