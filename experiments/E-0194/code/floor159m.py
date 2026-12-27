"""floor159m.py (host, numpy): step 159 M read again with the floor (every change of the run costs a fixed amount once, found in f161 / step 164) charged once an EVENT, not once a group. POST HOC: written after exch159m.py was read. Floor curve = mean 8 > 6 curve of the FIT texts' groups g00 to g03 (heads that keep no old content). Withheld texts of f163m / f158"""
import json,sys,numpy as np
import price159 as PR,price159m as PM,forks159m as FM
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
Q=PM.pair(PM.load(B,'fit'),PR.load(B,'fit'));m,s,w,h=PM.tables(Q);S=PR.surv(H=8192,scale=12288)
nm=np.nanmean;FL=PR.fill(nm(m[:,0,:4],(0,1)));print('floor by window x1000',np.round(1e3*FL,2))
wt=np.array([b-a for a,b in PR.WINS],float)
mid=PM.curves(m,s,w,h);L=PM.curL(w,h,np.ones(16));up=np.stack([mid[0]-FL,mid[1]-FL,L-FL]);up=np.maximum(up,0);A=FM.stage_bytes();tot=up@wt
print('above the floor, nats to delay 7168: 8>6 | 8>4 | 8>last ; share of 8>last ; share of bytes ; per MB of steps')
for g in range(15):
    t=tot[:,g];b=A[:,g]/1e6;print(f'g{g:02d} {t[0]:6.2f} {t[1]:6.2f} {t[2]:6.2f} ; {t[0]/t[2]:.2f} {t[1]/t[2]:.2f} ; {b[0]/b[2]:.2f} {b[1]/b[2]:.2f} ; {t[0]/b[0]:6.2f} {(t[1]-t[0])/(b[1]-b[0]):6.2f} {(t[2]-t[1])/max(b[2]-b[1],1e-9):6.2f}')
C=lambda k,n:np.concatenate([np.full(b-a,k[i]) for i,(a,b) in enumerate(PR.WINS)])[:n]
rng=np.random.default_rng(1);R=[];Y=[];D=[]
for i,(t,o) in enumerate(PM.pair(PM.load(B,'test'),PR.load(B,'test'))):
    _,hh,n,p,b,_,W=t;M=len(W);one={int(k[1:]):v[1][:M] for k,v in o[4].items() if v[0]['b'] is None};ix={6:0,4:1};f=(C(FL,M)*W).sum();P=np.array([[(C(up[q,g],M)*W).sum() for g in range(15)] for q in range(3)]);mn=min((v*W).sum() for v in one.values())
    for q,z in b.items():
        fb=sum(A[ix[s],j] for j,s in q)/1e6;kb=(z*W).sum();pb=sum(P[ix[s],j] for j,s in q);D.append((i,kb-f,pb))
        Y.append((i,(sum(A[ix[s],j]/A[2,j]*((one[j]*W).sum()-f) for j,s in q)-(kb-f))/fb,(sum(A[ix[s],j]/A[2,j]*P[2,j] for j,s in q)-pb)/fb,(sum(A[ix[s],j]/A[2,j]*(one[j]*W).sum()-0*f for j,s in q)-0*kb)/fb))
        for g,k in one.items(): R.append((i,((k*W).sum()/A[2,g]-kb/fb/1e6)*1e6,((f+P[2,g])/A[2,g]-(f+pb)/fb/1e6)*1e6))
R,Y,D=map(np.array,(R,Y,D));h=np.array([t[1] for t in PM.load(B,'test')])
def bo(v):
    r=[];
    for _ in range(4000): x=np.concatenate([rng.choice(np.nonzero(h==t)[0],(h==t).sum()) for t in(0,1)]);r.append(v[x].mean())
    return f'{v.mean():.3f} [{np.percentile(r,2.5):.3f}, {np.percentile(r,97.5):.3f}]'
T=lambda a,f:np.array([f(a[a[:,0]==i]) for i in range(16)])
print('exchanges right, floor once an event:',bo(T(R,lambda q:((q[:,1]>0)==(q[:,2]>0)).mean())),'| always spread',bo(T(R,lambda q:(q[:,1]>0).mean())),'| difference',bo(T(R,lambda q:((q[:,1]>0)==(q[:,2]>0)).mean()-(q[:,1]>0).mean())))
print('matched groups and bytes, above the floor: middle saves',bo(T(Y,lambda q:q[:,1].mean())),'nats a text and MB, predicted',bo(T(Y,lambda q:q[:,2].mean())))
print('damage of B rows above the floor: measured',bo(T(D,lambda q:q[:,1].mean())),'predicted',bo(T(D,lambda q:q[:,2].mean())),'corr over rows',np.corrcoef(D[:,1],D[:,2])[0,1].round(2))
