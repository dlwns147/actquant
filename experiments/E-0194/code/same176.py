"""same176.py: step 176 (p89 point 3, no GPU): does counting reinforcement change what arm R DOES? Same classes of prompts, caps, last widths A2, law A2F, same greedy search; only the price differs:
  R = 1/2 max(I, S) (priceR164.npz) against I = the published sum of squares alone (refit164.npz's a_st, a_kv), both with NO constant (model 'one')
  prints a class: rank correlation of lowering times, share of units moved by > 1,000 tokens, share of freed bytes that differ at a token (mean and worst over tokens), damage of both tables under each price, and the largest difference of damage"""
import os,sys,statistics
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import numpy as np,main164 as M,solve164r as S,solve164 as S4
from scipy.stats import spearmanr
PR,PI=S.RF.load(os.path.join(HERE,'priceR164.npz')),S.RF.load()
for c in 'abc':
    G=M.groups(c);D=[];W=[]
    for k,v in sorted(G.items()):
        p=statistics.median_low(sorted(v));C,w,cap,H=S.case(PR,M.CL[c][0],p,'one');I,*_=S.case(PI,M.CL[c][0],p,'one');assert cap==k[2] and (C.x==I.x).all() and (C.n==I.n).all() and np.allclose(C.B,I.B)
        a,b=S4.greedy(C),S4.greedy(I)
        for t in(a,b): assert (S4.walk(C.table(t),p,p+H,w)[0]<=cap).all()
        n=np.append(C.n,p+H);A,B=n[a],n[b];s=slice(0,C.S);df=abs(A-B);x=np.arange(p+1,p+H+1,64);la=A[s][:,None]<=x;lb=B[s][:,None]<=x;y=C.B[s][:,None];free=(la*y).sum(0);dif=(abs(la*1.-lb)*y).sum(0)/2;ok=free>0;q=dif[ok]/free[ok]
        ku=(abs((A[C.S:][:,None]<=x)*1.-(B[C.S:][:,None]<=x))).sum(0)
        z=lambda t:float(spearmanr(A[t],B[t])[0]);D.append((z(s),z(slice(C.S,None)),(df[s]>1000).mean()*100,(df[C.S:]>1000).mean()*100,q.mean()*100 if ok.any() else 0,q.max()*100 if ok.any() else 0,ku.mean(),C.cost(a),C.cost(b),I.cost(a),I.cost(b)));W.append(len(v))
    W=np.array(W);assert W.sum()==400;m=(W[:,None]*np.array(D)).sum(0)/400;mx=max(d[8]-d[7] for d in D)
    print(M.CL[c][0],len(W),'classes | rank corr. heads %.3f KV %.3f | moved > 1,000 tokens heads %.1f %% KV %.1f %% | state bytes freed that differ: mean %.1f %%, worst token %.1f %% | KV cuts of 128 that differ at a token %.1f'%tuple(m[:7]));print('   damage nats a text, price R: order R %.2f, order I %.2f (+%.1f %%, largest class difference %.2f nats) | price I: order R %.2f, order I %.2f'%(m[7],m[8],100*(m[8]/m[7]-1),mx,m[9],m[10]),flush=True)
