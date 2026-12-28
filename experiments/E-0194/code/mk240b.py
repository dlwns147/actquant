"""mk240b.py [DRY] (host): step 240 (b), the plan test, rule frozen in mk240.py. 40 texts of step 235 not in 236b, 5 a batch x 19 rows, specs q179c50V_r1 .. r8: R; X (gradient price) and N (fit240 price) at 2, 4, 6, 8 MB of state; the two full queues at N8: cap .50 and .60, at the end (E5, E6) and half way from the first cut (H5, H6), KV as each queue has it; GGA+PW's DP at 6 and 8 MB"""
import json,sys,numpy as np,sched179 as S;src=open('mk236b.py').read();D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';DRY=len(sys.argv)>1
x,_=S.load(S.O+'p179h_k1');xs,xk=map(np.asarray,S.prices(x,np.arange(32)));Z=np.load('../fit240.npz');W=np.array(S.W);ok=np.ones((768,5),bool);k=Z['kv'];Q=dict(X=(xs,xk),N=(np.c_[Z['state'][:,::-1],np.zeros(768)],np.c_[k[:,0],np.maximum(k[:,1]-k[:,0],1e-9)]));exec(src[src.index('def cut'):src.index('P={}')])
P={};KV={}
for F in(2,4,6,8):
    for a in Q: P[f'{a}{F}'],g=cut(Q[a][0],F*1e6);print(a,F,int(g),{int(w):int((P[f'{a}{F}']==w).sum()) for w in W})
    print('  heads differing',int((P[f'X{F}']!=P[f'N{F}']).sum()))
    if F>4: P[f'G{F}']=np.array(S.gga(int(S.UB-F*1e6)))
for r,c in((.5,'5'),(.6,'6')):
    for a in Q:
        p=1024;E,e=S.solve('Q',S.cap(r,'N8',p),p,12288,*Q[a],ok,0);mid=(E[0][0]+e)//2;s=np.full(768,8);v=np.full(64,4);h=None
        for n,q,i,w in E:
            if n>mid and h is None: h=(s.copy(),v.copy())
            (s if q=='s' else v)[i]=w
        P[a+'H'+c],KV[a+'H'+c]=h or (s,v);P[a+'E'+c],KV[a+'E'+c]=s,v;print(a,r,'reach',e-p,'| half way: state',{int(w):int((P[a+'H'+c]==w).sum()) for w in W},'KV mean',KV[a+'H'+c].mean().round(2),'| end: state',{int(w):int((s==w).sum()) for w in W},'KV',v.mean().round(2),'| L0h17,16 at',P[a+'E'+c][[17,16]])
assert len(P)==18;src2=src[src.index('T={}'):].replace("permutation(sorted(T))[:40]","permutation(sorted(T))[40:80]").replace('_236{a}#1','_240{a}#1').replace("'s236'+a","'s240'+a").replace("'step 236b'","'step 240b'").replace("f'n{b+1}.json'","f'r{b+1}.json'").replace("'n%d'","'r%d'");assert src2.count('240')==3 and '[40:80]' in src2;exec(src2)
